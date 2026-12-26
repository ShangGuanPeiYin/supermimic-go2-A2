"""Single-environment native MuJoCo A2 reference backend. Units are SI."""

import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .geometry import FOOT_RADIUS, WIDTH, make_course

LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(
    f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")
)
CONTROL_DT = 0.02
SIM_DT = 0.0025
MIN_BASE_CLEARANCE = 0.18
SHANK_WEIGHT_FRACTION = 0.10
SHANK_SUPPORT_STEPS = 6  # 120 ms at 50 Hz

DEFAULT_XML = Path(__file__).resolve().parents[2] / "assets/a2/a2.xml"


def _vec(values):
    return " ".join(format(float(x), ".12g") for x in values)


def build_scene(asset, course, visuals=False):
    """Compile source MJCF losslessly for dynamics, optionally loading its visual meshes."""
    root = ET.parse(asset).getroot()
    if visuals:
        root.find("compiler").set("meshdir", str(asset.parent / "assets"))
    else:
        root.remove(root.find("asset"))
        for body in root.iter("body"):
            for geom in body.findall("geom"):
                if geom.get("class") == "visual":
                    body.remove(geom)
    root.find("worldbody/body").set("pos", "0 0 0.4")
    ET.SubElement(
        root, "option", timestep=str(SIM_DT), integrator="implicitfast", cone="elliptic"
    )
    for joint in root.iter("joint"):
        if joint.get("name") in JOINTS:
            joint.set("armature", ".03")
    for geom in root.iter("geom"):
        if geom.get("class") == "collision":
            # Disjoint bits enable terrain contacts and suppress inter-leg self contacts.
            geom.attrib.update(
                contype="1", conaffinity="0", condim="3", friction=".8 .005 .0001"
            )
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 -2 5", dir="0 .3 -1", directional="true")
    for name, box, angle in zip(course.names, course.boxes, course.box_angles):
        ET.SubElement(
            world,
            "geom",
            name="course_" + name,
            type="box",
            pos=_vec(box[:3]),
            size=_vec(box[3:]),
            quat=_vec((math.cos(angle / 2), 0, math.sin(angle / 2), 0)),
            group="0",
            contype="2",
            conaffinity="1",
            condim="3",
            friction=".8 .005 .0001",
            rgba=".42 .47 .52 1",
        )
    return ET.tostring(root, encoding="unicode")


class A2Env:
    def __init__(
        self,
        course="flat",
        level=0,
        flights=1,
        asset=None,
        seed=0,
        visuals=False,
        episode_steps=1500,
    ):
        self.asset = (
            Path(asset or os.environ.get("SUPERMIMIC_A2_XML", DEFAULT_XML))
            .expanduser()
            .resolve()
        )
        if not self.asset.is_file():
            raise FileNotFoundError(
                f"{self.asset}: install with python tools/setup_a2_asset.py or pass asset="
            )
        self.geometry = make_course(course, level, flights, seed)
        self.model = mujoco.MjModel.from_xml_string(
            build_scene(self.asset, self.geometry, visuals)
        )
        self.data = mujoco.MjData(self.model)
        self.base = self.model.body("base_link").id
        joints = [self.model.joint(n) for n in JOINTS]
        self.qidx = np.array([j.qposadr.item() for j in joints])
        self.vidx = np.array([j.dofadr.item() for j in joints])
        self.lower, self.upper = self.model.jnt_range[[j.id for j in joints]].T.copy()
        self.default_q = np.array(
            [-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8]
        )
        self.kp = np.tile([100.0, 100.0, 150.0], 4)
        self.kd = np.tile([4.0, 4.0, 6.0], 4)
        self.limits = np.tile([120.0, 120.0, 180.0], 4)
        self.target_height = 0.38
        self.episode_steps = episode_steps
        self.foot_geoms = np.array(
            [self.model.geom(leg + "_foot_collision").id for leg in LEGS]
        )
        self.shanks = np.array([self.model.body(leg + "_calf").id for leg in LEGS])
        self.end = self.model.geom("course_end").id
        self.middle = (
            self.model.geom("course_middle").id
            if self.geometry.mid_x is not None
            else -1
        )
        self.terrain = set(
            self.model.geom("course_" + name).id for name in self.geometry.names
        )
        self.leg_parts = {
            self.model.geom(i).id
            for i in range(self.model.ngeom)
            if "_calf" in self.model.geom(i).name or "_thigh" in self.model.geom(i).name
        }
        self.shank_parts = {
            i for i in self.leg_parts if "_calf" in self.model.geom(i).name
        }
        self.weight = float(
            self.model.body_mass.sum() * np.linalg.norm(self.model.opt.gravity)
        )
        self.friction = 0.8
        self.command = np.zeros(3, dtype=np.float32)
        self.last_action = np.zeros(12)
        self.reset(seed=seed)

    def reset(self, seed=None, lateral=0.0, yaw=0.0, command=None, friction=0.8):
        if not np.isfinite(friction) or friction <= 0:
            raise ValueError("Expected positive friction")
        self.friction = float(friction)
        self.model.geom_friction[:, 0] = self.friction
        self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [0.0, lateral, self.geometry.start_z + self.target_height]
        self.data.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        self.data.qpos[self.qidx] = self.default_q
        self.command[:] = [0.35, 0.0, 0.0] if command is None else command
        self.last_action.fill(0)
        self.ticks = self.stationary = self.shank_steps = 0
        self.support_height = self.geometry.start_z
        self.failure_reason = None
        self.mid_passed = self.middle == -1
        self.stopping = False
        self.outcome = "active"
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def raycast(self, origins_body, directions_body, max_range=3.0):
        """Nearest surface only; a ray intercepted by the robot produces an invalid return."""
        origins = np.asarray(origins_body, dtype=np.float64)
        dirs = np.asarray(directions_body, dtype=np.float64)
        if origins.shape != dirs.shape or dirs.ndim != 2 or dirs.shape[-1] != 3:
            raise ValueError("Rays must be [R,3] with matching origins")
        norm = np.linalg.norm(dirs, axis=1, keepdims=True)
        if np.any(norm <= 0):
            raise ValueError("Zero ray direction")
        dirs = dirs / norm
        matrix = self.data.xmat[self.base].reshape(3, 3)
        points = np.zeros_like(origins, dtype=np.float32)
        valid = np.zeros(len(dirs), dtype=bool)
        groups = np.array([1, 0, 0, 1, 0, 0], np.uint8)
        for origin in np.unique(origins, axis=0):
            idx = np.flatnonzero((origins == origin).all(-1))
            n = len(idx)
            geom = np.full(n, -1, np.int32)
            dist = np.full(n, -1.0, np.float64)
            ray = (dirs[idx] @ matrix.T).ravel()
            mujoco.mj_multiRay(
                self.model,
                self.data,
                self.data.xpos[self.base] + matrix @ origin,
                ray,
                groups,
                1,
                -1,
                geom,
                dist,
                None,
                n,
                max_range,
            )
            keep = (
                (dist <= max_range) & (dist >= 0.15) & np.isin(geom, list(self.terrain))
            )
            good = idx[keep]
            valid[good] = True
            points[good] = origin + dirs[good] * dist[keep, None]
        return points, valid

    def _contacts(self):
        contacts = np.zeros(4, bool)
        ends = np.zeros(4, bool)
        middle = body = False
        leg_collision = 0
        shank_load = 0.0
        wrench = np.empty(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.terrain:
                surface, robot, sign = a, b, 1
            elif b in self.terrain:
                surface, robot, sign = b, a, -1
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            if wrench[0] <= 1.0:
                continue
            body |= self.model.geom_bodyid[robot] == self.base
            leg_collision += int(robot in self.leg_parts)
            if robot in self.shank_parts:
                shank_load += max(0.0, sign * contact.frame[2] * wrench[0])
            feet = np.flatnonzero(self.foot_geoms == robot)
            if not len(feet) or sign * contact.frame[2] < 0.5:
                continue
            foot = feet[0]
            contacts[foot] = wrench[0] > 5.0 or contacts[foot]
            ends[foot] |= surface == self.end and wrench[0] > 5.0
            middle |= surface == self.middle
        return contacts, ends, middle, body, leg_collision, shank_load / self.weight

    def _surface_below(self, xyz):
        boxes, angle = self.geometry.boxes, self.geometry.box_angles
        x, y = xyz[..., None, 0] - boxes[:, 0], xyz[..., None, 1] - boxes[:, 1]
        c, s = np.cos(angle), np.sin(angle)
        local_x = (x - boxes[:, 5] * s) / c
        covers = (np.abs(local_x) <= boxes[:, 3] + 1.0e-8) & (np.abs(y) <= boxes[:, 4])
        top = boxes[:, 2] + (boxes[:, 5] - s * x) / c
        eligible = covers & (top <= xyz[..., None, 2] + 0.006)
        return np.max(np.where(eligible, top, -np.inf), axis=-1)

    def observe(self):
        data = self.data
        p = data.qpos[:3]
        R = data.xmat[self.base].reshape(3, 3)
        vel = np.empty(6)
        mujoco.mj_objectVelocity(
            self.model, data, mujoco.mjtObj.mjOBJ_XBODY, self.base, vel, 0
        )
        # mj_objectVelocity follows the body-frame origin used by xpos.
        q, qd = data.qpos[self.qidx], data.qvel[self.vidx]
        obs = np.r_[q - self.default_q, qd, R.T @ vel[:3], -R[2], self.last_action]
        state = np.r_[p, data.qpos[3:7], vel[3:], vel[:3], q, qd]
        feet = data.geom_xpos[self.foot_geoms].copy()
        shanks = (data.xpos[self.shanks] + feet) * 0.5
        clearance = feet[:, 2] - FOOT_RADIUS - self._surface_below(feet)
        mask = np.isfinite(clearance)
        contacts, ends, middle, body, legs, shank_load = self._contacts()
        support = self._support_at_body(p, feet, contacts)
        return dict(
            state=state.astype("f"),
            obs=obs.astype("f"),
            contacts=contacts,
            feet=feet.astype("f"),
            shanks=shanks.astype("f"),
            clearances=np.where(mask, clearance, 0.0).astype("f"),
            clearance_mask=mask,
            terminal_feet=ends,
            middle_contact=middle,
            body_contact=body,
            leg_collisions=legs,
            support_height=support,
            base_clearance=float(p[2] - support),
            shank_support=shank_load,
            failure_reason=self.failure_reason,
            progress=float(p[0]),
            command=self.command.copy(),
            outcome=self.outcome,
        )

    def step(self, action):
        if self.outcome != "active":
            raise RuntimeError("Reset completed episodes before stepping")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("action must contain 12 finite joint offsets")
        self.last_action[:] = np.clip(action, -3.0, 3.0)
        target = np.clip(
            self.default_q + 0.25 * self.last_action, self.lower, self.upper
        )
        for substep in range(8):
            if substep % 2 == 0:  # 200 Hz motor feedback, 400 Hz physics, 50 Hz policy
                torque = (
                    self.kp * (target - self.data.qpos[self.qidx])
                    - self.kd * self.data.qvel[self.vidx]
                )
                self.data.qfrc_applied[self.vidx] = np.clip(
                    torque, -self.limits, self.limits
                )
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.ticks += 1
        result = self.observe()
        self._advance_route(result)
        result.update(outcome=self.outcome, command=self.command.copy())
        return result

    def _support_at_body(self, base, feet, contacts):
        # During flight keep the most recent load-bearing level. On stairs the base
        # may overhang a higher tread before the supporting feet leave a lower one.
        if not np.any(contacts):
            return self.support_height
        foot_reference = feet[contacts, 2] - FOOT_RADIUS
        projection = self._surface_below(np.array([base[0], base[1], 100.0]))
        if not np.isfinite(projection):
            return float(np.median(foot_reference))
        return float(np.clip(projection, foot_reference.min(), foot_reference.max()))

    def _advance_route(self, r):
        p, feet = r["state"][:3], r["feet"]
        self.support_height = r["support_height"]
        self.shank_steps = (
            self.shank_steps + 1 if r["shank_support"] >= SHANK_WEIGHT_FRACTION else 0
        )
        if not np.isfinite(r["state"]).all():
            self.failure_reason = "nonfinite"
        elif r["body_contact"]:
            self.failure_reason = "body_contact"
        elif self.data.xmat[self.base, 8] < 0.45:
            self.failure_reason = "tipped"
        elif r["base_clearance"] < MIN_BASE_CLEARANCE or p[2] < -0.10:
            self.failure_reason = "base_too_low"
        elif self.shank_steps >= SHANK_SUPPORT_STEPS:
            self.failure_reason = "sustained_shank_support"
        r["failure_reason"] = self.failure_reason
        if self.failure_reason is not None:
            self.outcome = "fall"
        elif (
            abs(p[1]) > WIDTH / 2
            or np.abs(feet[:, 1]).max() > WIDTH / 2
            or p[0] < -1.8
            or p[0] > self.geometry.length
        ):
            self.outcome = "off_course"
        else:
            if (
                r["middle_contact"]
                and self.geometry.mid_x is not None
                and abs(p[0] - self.geometry.mid_x) < 0.8
            ):
                self.mid_passed = True
            inside = np.all(
                (feet[:, 0] >= self.geometry.goal_x)
                & (feet[:, 0] <= self.geometry.length)
            )
            if self.mid_passed and inside and np.all(r["terminal_feet"]):
                self.stopping = True
            if self.stopping:
                self.command.fill(0)
                stable = (
                    inside
                    and r["terminal_feet"].all()
                    and r["shank_support"] < SHANK_WEIGHT_FRACTION
                    and np.linalg.norm(r["state"][7:10]) < 0.10
                    and np.linalg.norm(r["state"][10:13]) < 0.25
                )
                self.stationary = self.stationary + 1 if stable else 0
            if self.stationary >= 50:
                self.outcome = "passed"
            elif self.ticks >= self.episode_steps:
                self.outcome = "timeout"
