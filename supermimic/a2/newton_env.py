"""Newton / MuJoCo-Warp physics with the reference A2 observation and route interface.

Newton owns integration. Once per control tick a read-only MuJoCo mirror supplies
body geometry and first-return ray queries in the same
coordinate system as the native reference backend. Contact labels use Newton solver forces.
"""
import mujoco
import newton
import mujoco_warp
import numpy as np
import warp as wp

from .environment import A2Env, JOINTS, SIM_DT, build_scene


@wp.kernel
def _pd_torques(q: wp.array(dtype=float), qd: wp.array(dtype=float),
                qidx: wp.array(dtype=int), didx: wp.array(dtype=int),
                target: wp.array(dtype=float), kp: wp.array(dtype=float),
                kd: wp.array(dtype=float), limits: wp.array(dtype=float),
                force: wp.array(dtype=float)):
    i = wp.tid()
    torque = kp[i] * (target[i] - q[qidx[i]]) - kd[i] * qd[didx[i]]
    force[didx[i]] = wp.clamp(torque, -limits[i], limits[i])


def classify_contacts(env, pairs, normals, forces):
    feet, ends = np.zeros(4, bool), np.zeros(4, bool)
    middle = body = False
    legs = 0
    shank_load = 0.
    for (a, b), nz, normal_force in zip(pairs, normals, forces[:, 0]):
        if normal_force <= 1.:
            continue
        if a in env.terrain:
            terrain, robot = a, b
        elif b in env.terrain:
            terrain, robot, nz = b, a, -nz
        else:
            continue
        body |= env.model.geom_bodyid[robot] == env.base
        legs += int(robot in env.leg_parts)
        if robot in env.shank_parts:
            shank_load += max(0.,nz*normal_force)
        contact_foot = np.flatnonzero(env.foot_geoms == robot)
        if nz >= .5 and len(contact_foot):
            middle |= terrain == env.middle
            if normal_force > 5.:
                feet[contact_foot[0]] = True
                ends[contact_foot[0]] |= terrain == env.end
    return feet, ends, middle, body, legs, shank_load/env.weight


class NewtonA2Env(A2Env):
    def __init__(self, *args, device="cuda:0", **kwargs):
        self.solver = None
        self._solved_contacts = None
        self._solver_friction = None
        self._graph = None
        super().__init__(*args, **kwargs)
        self.wp_device = wp.get_device(device)
        with wp.ScopedDevice(self.wp_device):
            builder = newton.ModelBuilder()
            builder.add_mjcf(build_scene(self.asset, self.geometry), parse_visuals=False,
                             enable_self_collisions=True)
            self.newton_model = builder.finalize()
            self.solver = newton.solvers.SolverMuJoCo(
                self.newton_model, use_mujoco_contacts=True, njmax=256, nconmax=96,
                integrator="implicitfast", cone="elliptic",
                use_mujoco_cpu=self.wp_device.is_cpu,
            )
            self.states = [self.newton_model.state(), self.newton_model.state()]
            self.control = self.newton_model.control()
            labels = [label.rsplit("/", 1)[-1] for label in self.newton_model.joint_label]
            joint_ids = [labels.index(name) for name in JOINTS]
            qstarts = self.newton_model.joint_q_start.numpy()
            dstarts = self.newton_model.joint_qd_start.numpy()
            self._qidx = qstarts[joint_ids]
            self._didx = dstarts[joint_ids]
            self._qidx_wp = wp.array(self._qidx, dtype=int)
            self._didx_wp = wp.array(self._didx, dtype=int)
            self._kp = wp.array(self.kp.astype("f"), dtype=float)
            self._kd = wp.array(self.kd.astype("f"), dtype=float)
            self._limits = wp.array(self.limits.astype("f"), dtype=float)
            self._targets = wp.zeros(12, dtype=float)
            # MJWarp's MuJoCo data uses wxyz and local angular velocity, as does
            # the reference MjData. Translate joint addresses via Newton ids.
            solver_model = self.solver.mj_model
            mapping = self.solver.mjc_jnt_to_newton_jnt.numpy()[0].tolist()
            solver_joints = [mapping.index(j) for j in joint_ids]
            self._mirror_qidx = solver_model.jnt_qposadr[solver_joints]
            self._mirror_didx = solver_model.jnt_dofadr[solver_joints]
            free_joint, = np.flatnonzero(solver_model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
            self._free_q = int(qstarts[mapping[free_joint]])
            self._mirror_free_q = int(solver_model.jnt_qposadr[free_joint])
            self._mirror_free_d = int(solver_model.jnt_dofadr[free_joint])
            shape_ids = self.solver.mjc_geom_to_newton_shape.numpy()[0]
            labels = self.newton_model.shape_label
            self._mirror_geom = np.array([
                self.model.geom(labels[idx].rsplit("/", 1)[-1]).id for idx in shape_ids
            ])
            if not self.wp_device.is_cpu:
                capacity = self.solver.mjw_data.contact.geom.shape[0]
                self._contact_ids = wp.array(np.arange(capacity, dtype=np.int32), dtype=int)
                self._forces = wp.zeros(capacity, dtype=wp.spatial_vector)
            self._reset_newton()

    def _reset_newton(self):
        self._solved_contacts = None
        if self._solver_friction != self.friction:
            self.newton_model.shape_material_mu.fill_(self.friction)
            self.solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            self._solver_friction = self.friction
        self.solver.reset(self.states[0])
        coords = self.newton_model.joint_q.numpy().copy()
        root = self._free_q
        coords[root:root+3] = self.data.qpos[:3]
        coords[root+3:root+7] = self.data.qpos[[4,5,6,3]]
        coords[self._qidx] = self.data.qpos[self.qidx]
        self.states[0].joint_q.assign(coords)
        self.states[0].joint_qd.zero_()
        self.control.joint_f.zero_()
        newton.eval_fk(self.newton_model, self.states[0].joint_q,
                       self.states[0].joint_qd, self.states[0])

    def reset(self, *args, **kwargs):
        self._solved_contacts = None
        result = super().reset(*args, **kwargs)
        if self.solver is not None:
            with wp.ScopedDevice(self.wp_device):
                self._reset_newton()
        return result

    def _contacts(self):
        if self._solved_contacts is None:
            return super()._contacts()
        return self._solved_contacts

    def _classify_solved_contacts(self):
        """Use impulses from the final physical substep for support and route events."""
        if self.wp_device.is_cpu:
            d = self.solver.mj_data
            pairs = d.contact.geom.copy()
            normals = d.contact.frame.reshape(-1, 3, 3)[:, 0, 2]
            forces = np.zeros((d.ncon, 6))
            for i in range(d.ncon):
                mujoco.mj_contactForce(self.solver.mj_model, d, i, forces[i])
        else:
            d = self.solver.mjw_data
            count = min(int(d.nacon.numpy()[0]), self._contact_ids.shape[0])
            mujoco_warp.contact_force(self.solver.mjw_model, d, self._contact_ids, False, self._forces)
            pairs = d.contact.geom.numpy()[:count]
            normals = d.contact.frame.numpy()[:count, 0, 2]
            forces = self._forces.numpy()[:count]
        return classify_contacts(self, self._mirror_geom[pairs], normals, forces)

    def _read_newton_state(self):
        self._solved_contacts = self._classify_solved_contacts()
        if self.wp_device.is_cpu:
            q, qd = self.solver.mj_data.qpos, self.solver.mj_data.qvel
        else:
            q = self.solver.mjw_data.qpos.numpy()[0]
            qd = self.solver.mjw_data.qvel.numpy()[0]
        root_q, root_d = self._mirror_free_q, self._mirror_free_d
        self.data.qpos[:7] = q[root_q:root_q+7]
        self.data.qvel[:6] = qd[root_d:root_d+6]
        self.data.qpos[self.qidx] = q[self._mirror_qidx]
        self.data.qvel[self.vidx] = qd[self._mirror_didx]
        self.data.qfrc_applied[self.vidx] = self.control.joint_f.numpy()[self._didx]
        self.data.time = (self.ticks + 1) * .02
        mujoco.mj_forward(self.model, self.data)

    def _advance_physics(self):
        for substep in range(8):
            current, following = self.states
            if substep % 2 == 0:
                wp.launch(_pd_torques, dim=12, inputs=[
                    current.joint_q, current.joint_qd, self._qidx_wp, self._didx_wp,
                    self._targets, self._kp, self._kd, self._limits, self.control.joint_f,
                ])
            self.solver.step(current, following, self.control, None, SIM_DT)
            self.states.reverse()

    def step(self, action):
        if self.outcome != "active":
            raise RuntimeError("Reset completed episodes before stepping")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("action must contain 12 finite joint offsets")
        self.last_action[:] = np.clip(action, -3., 3.)
        target = np.clip(self.default_q + .25*self.last_action, self.lower, self.upper)
        with wp.ScopedDevice(self.wp_device):
            self._targets.assign(target.astype(np.float32))
            if self.wp_device.is_cpu:
                self._advance_physics()
            else:
                if self._graph is None:
                    with wp.ScopedCapture() as capture:
                        self._advance_physics()
                    self._graph = capture.graph
                wp.capture_launch(self._graph)
            self._read_newton_state()
        self.ticks += 1
        result = self.observe()
        self._advance_route(result)
        result.update(outcome=self.outcome, command=self.command.copy())
        return result
