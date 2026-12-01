"""Out-of-objective one-frame forward probe for an already fitted MuJoCo trajectory.

Resets at each sample. It is deliberately not an autonomous gait controller or a rollout
of the entire clip. Only internal joint torques are applied; the free base is unactuated.
"""
import math

import mujoco
import numpy as np


def forward_probe(proxy, qpos, points, com, frames, fps):
    m = proxy.model
    report = {'samples_requested': len(frames), 'samples_completed': 0, 'unstable_samples': 0,
              'com_next_error_p90_mm': None, 'all_sites_next_rms_p90_mm': None}
    if not frames:
        return report
    dt = 1. / fps
    old_h = m.opt.timestep
    steps = math.ceil(dt / min(old_h, .002))
    if steps > 128:
        return dict(report, skipped='source fps too low for the bounded one-frame probe')
    d = mujoco.MjData(m)
    mass_matrix = np.zeros((m.nv, m.nv)); v_left = np.zeros(m.nv); v_right = np.zeros(m.nv); err = np.zeros(m.nv); target = np.zeros(m.nq)
    # Nominal cap, NOT an anatomical actuator model. Identical controller on A and B.
    tau_max = .3 * float(m.body_mass.sum()) * abs(m.opt.gravity[2]) * proxy.size_m
    wn = 30.  # rad/s nominal joint tracking frequency
    com_err, pt_err = [], []
    try:
        m.opt.timestep = dt / steps
        for t in frames:
            mujoco.mj_resetData(m, d)
            mujoco.mj_differentiatePos(m, v_left, dt, qpos[t-1], qpos[t]); mujoco.mj_differentiatePos(m, v_right, dt, qpos[t], qpos[t+1])
            d.qpos[:] = qpos[t]; d.qvel[:] = (v_left + v_right) * .5
            # The reference pose advances at its measured speed; only internal joints track it.
            for j in range(steps):
                mujoco.mj_forward(m, d)
                target[:] = qpos[t]; mujoco.mj_integratePos(m, target, v_right, j * m.opt.timestep)
                mujoco.mj_differentiatePos(m, err, 1., d.qpos, target)
                mujoco.mj_fullM(m, mass_matrix, d.qM)
                # Coupled computed torque, not independent diagonal springs: isolated
                # diagonal gains are unstable on co-located lightweight helper joints.
                # Solve the 6 free-base equations with exactly zero external drive.
                aj = wn**2 * err[6:] + 2*wn*(v_right[6:] - d.qvel[6:])
                ar = np.linalg.solve(mass_matrix[:6, :6], -d.qfrc_bias[:6] - mass_matrix[:6, 6:] @ aj)
                cmd = mass_matrix[6:, :6] @ ar + mass_matrix[6:, 6:] @ aj + d.qfrc_bias[6:]
                d.qfrc_applied[6:] = cmd * min(1., tau_max / max(1e-12, np.max(abs(cmd), initial=0.)))
                mujoco.mj_step(m, d)
                if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
                    break
            else:
                mujoco.mj_forward(m, d)
                if not np.any(d.warning.number) and np.isfinite(d.site_xpos).all():
                    com_err.append(np.linalg.norm(d.subtree_com[m.body('shared_root').id] - com[t+1]))
                    pt_err.append(np.sqrt(np.mean(np.sum((d.site_xpos[proxy.kp_sites] - points[t+1])**2, axis=1))))
                    continue
            report['unstable_samples'] += 1
    finally:
        m.opt.timestep = old_h
    if com_err:
        report.update(samples_completed=len(com_err), com_next_error_p90_mm=float(1000*np.percentile(com_err,90)),
                      all_sites_next_rms_p90_mm=float(1000*np.percentile(pt_err,90)))
    return report
