"""Shared Newton/MJWarp solver for a batch of identical A2 courses on one GPU."""

import mujoco
import mujoco_warp
import newton
import numpy as np
import warp as wp

from .environment import JOINTS, SIM_DT, build_scene
from .newton_env import _pd_torques, classify_contacts


class NewtonA2Batch:
    """Mirrors expose native raycasting and route state. Dynamics run jointly on GPU.

    Call mirror.reset(...) before reset(indices) and replace a batch when its collision
    geometry changes. One solver integrates all worlds; per-episode friction may differ.
    """

    def __init__(self, mirrors, device="cuda:0"):
        if not mirrors:
            raise ValueError("an A2 batch needs at least one mirror")
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("batched Newton physics requires a CUDA device")
        self.mirrors = tuple(mirrors)
        ref = mirrors[0]
        self.count = len(mirrors)
        if any(e.asset != ref.asset or e.geometry.names != ref.geometry.names or
               not np.array_equal(e.geometry.boxes, ref.geometry.boxes) or
               not np.array_equal(e.geometry.box_angles, ref.geometry.box_angles) for e in mirrors):
            raise ValueError("all mirrors must have identical A2 asset and physical course geometry")
        with wp.ScopedDevice(self.device):
            template = newton.ModelBuilder()
            template.add_mjcf(build_scene(ref.asset, ref.geometry), parse_visuals=False)
            scene = newton.ModelBuilder()
            scene.replicate(template, self.count)
            self.model = scene.finalize()
            self.solver = newton.solvers.SolverMuJoCo(
                self.model, separate_worlds=True, use_mujoco_contacts=True,
                integrator="implicitfast", cone="elliptic", njmax=256, nconmax=96,
            )
            self.states = [self.model.state(), self.model.state()]
            self.control = self.model.control()
            names = [s.rsplit("/", 1)[-1] for s in self.model.joint_label]
            jids = [names.index(n) for n in JOINTS]
            self.local_q = self.model.joint_q_start.numpy()[jids]
            self.local_d = self.model.joint_qd_start.numpy()[jids]
            nq = self.model.joint_coord_count // self.count
            nv = self.model.joint_dof_count // self.count
            qidx = self.local_q + nq*np.arange(self.count)[:, None]
            self.didx = self.local_d + nv*np.arange(self.count)[:, None]
            self.qidx_wp = wp.array(qidx.flatten(), dtype=int)
            self.didx_wp = wp.array(self.didx.flatten(), dtype=int)
            self.kp, self.kd, self.limits = [
                wp.array(np.tile(x, self.count), dtype=float) for x in (ref.kp, ref.kd, ref.limits)]
            self.targets = wp.zeros(12*self.count, dtype=float)
            mapping = self.solver.mjc_jnt_to_newton_jnt.numpy()[0].tolist()
            solver_joints = [mapping.index(j) for j in jids]
            mj = self.solver.mj_model
            self.read_q = mj.jnt_qposadr[solver_joints]
            self.read_d = mj.jnt_dofadr[solver_joints]
            free_joint, = np.flatnonzero(mj.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
            self.root = self.model.joint_q_start.numpy()[mapping[free_joint]]
            self.root_q = mj.jnt_qposadr[free_joint]
            self.root_d = mj.jnt_dofadr[free_joint]
            shape_ids = self.solver.mjc_geom_to_newton_shape.numpy()[0]
            self.mirror_geom = np.array([ref.model.geom(self.model.shape_label[i].rsplit("/", 1)[-1]).id for i in shape_ids])
            cap = self.solver.mjw_data.contact.geom.shape[0]
            self.contact_ids = wp.array(np.arange(cap, dtype=np.int32), dtype=int)
            self.forces = wp.zeros(cap, dtype=wp.spatial_vector)
            self.friction = np.full(self.count, np.nan)
            self.reset()
            self.graph = None

    def reset(self, indices=None):
        with wp.ScopedDevice(self.device):
            indices = list(range(self.count) if indices is None else indices)
            if not indices:
                return
            mask = np.zeros(self.count + 1, dtype=bool)
            mask[indices] = True
            self.solver.reset(self.states[0], world_mask=wp.array(mask, dtype=bool))
            q = self.states[0].joint_q.numpy().reshape(self.count, -1)
            qd = self.states[0].joint_qd.numpy().reshape(self.count, -1)
            mu = np.array([e.friction for e in self.mirrors])
            if not np.array_equal(mu, self.friction):
                material = self.model.shape_material_mu
                material.assign(np.repeat(mu.astype("f"), material.shape[0] // self.count))
                self.solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                self.friction = mu
            for i in indices:
                e = self.mirrors[i]
                q[i,self.root:self.root+3] = e.data.qpos[:3]
                q[i,self.root+3:self.root+7] = e.data.qpos[[4,5,6,3]]
                q[i,self.local_q] = e.data.qpos[e.qidx]
                qd[i] = 0.
            self.states[0].joint_q.assign(q.ravel())
            self.states[0].joint_qd.assign(qd.ravel())
            newton.eval_fk(self.model,self.states[0].joint_q,self.states[0].joint_qd,self.states[0])

    def _advance(self):
        for substep in range(8):
            current, following = self.states
            if substep % 2 == 0:
                wp.launch(_pd_torques, dim=12*self.count, inputs=[
                    current.joint_q, current.joint_qd, self.qidx_wp, self.didx_wp,
                    self.targets, self.kp, self.kd, self.limits, self.control.joint_f,
                ])
            self.solver.step(current, following, self.control, None, SIM_DT)
            self.states.reverse()

    def step(self, actions):
        actions = np.asarray(actions, np.float32)
        if actions.shape != (self.count, 12) or not np.isfinite(actions).all():
            raise ValueError("expected finite actions [worlds,12]")
        if any(e.outcome != "active" for e in self.mirrors):
            raise RuntimeError("reset completed worlds before stepping")
        ref = self.mirrors[0]
        actions = np.clip(actions, -3., 3.)
        targets = np.clip(ref.default_q + .25*actions, ref.lower, ref.upper)
        with wp.ScopedDevice(self.device):
            self.targets.assign(targets.astype("f").ravel())
            if self.graph is None:
                # Capturing enqueues no simulation work. Launch exactly once below.
                with wp.ScopedCapture() as capture:
                    self._advance()
                self.graph = capture.graph
            wp.capture_launch(self.graph)
            d = self.solver.mjw_data
            mujoco_warp.contact_force(self.solver.mjw_model,d,self.contact_ids,False,self.forces)
            n = min(int(d.nacon.numpy()[0]), self.contact_ids.shape[0])
            pairs = self.mirror_geom[d.contact.geom.numpy()[:n]]
            forces = self.forces.numpy()[:n]
            normals = d.contact.frame.numpy()[:n,0,2]
            worlds = d.contact.worldid.numpy()[:n]
            q, qd = d.qpos.numpy(), d.qvel.numpy()
            torque = self.control.joint_f.numpy()[self.didx]
        results = []
        for i, e in enumerate(self.mirrors):
            e.last_action[:] = actions[i]
            e.data.qpos[:7] = q[i,self.root_q:self.root_q+7]
            e.data.qvel[:6] = qd[i,self.root_d:self.root_d+6]
            e.data.qpos[e.qidx] = q[i,self.read_q]
            e.data.qvel[e.vidx] = qd[i,self.read_d]
            e.data.qfrc_applied[e.vidx] = torque[i]
            e.ticks += 1
            e.data.time = .02*e.ticks
            mujoco.mj_forward(e.model,e.data)
            r = e.observe()
            w = worlds == i
            contact = classify_contacts(e, pairs[w], normals[w], forces[w])
            for key, value in zip(("contacts","terminal_feet","middle_contact","body_contact","leg_collisions","shank_support"),contact):
                r[key] = value
            r["support_height"] = e._support_at_body(r["state"][:3],r["feet"],r["contacts"])
            r["base_clearance"] = float(r["state"][2]-r["support_height"])
            e._advance_route(r)
            r.update(outcome=e.outcome,command=e.command.copy())
            results.append(r)
        return results

    def close(self):
        self.graph = None
        self.solver = None
        self.control = None
        self.states = []
        self.model = None
