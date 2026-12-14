"""IKActionEnv 자세 항 — 손끝은 그대로 두고 팔 모양만 기본 자세 쪽으로 당겨야 한다."""

import os

import numpy as np
import pytest

pytest.importorskip("robosuite")
TASK_FROM = "outputs/stg_narrow_20261208/nsweep/full15/policy_epoch1330.pt"
pytestmark = pytest.mark.skipif(not os.path.exists(TASK_FROM), reason="체크포인트 없음")


def _ik_env():
    from square_assembly.envs.robomimic.factory import IKActionEnv
    from square_assembly.scripts.oracle_steps_to_go import make_oracle_env, oracle_task

    env = make_oracle_env(oracle_task(TASK_FROM))
    e = env
    while not isinstance(e, IKActionEnv):
        e = getattr(e, "env", None) or e._env
    return env, e


def test_posture_pulls_swivel_toward_rest_keeping_eef(monkeypatch):
    import mujoco

    from square_assembly.envs.robomimic.factory import IKActionEnv

    env, ik = _ik_env()
    raw = env.env
    rb = raw.robots[0]
    qi = np.asarray(rb._ref_joint_pos_indexes)
    site = rb.eef_site_id[rb.arms[0]]
    rest = np.asarray(rb.init_qpos)
    # 손끝은 그대로인 채 팔꿈치만 돌린 자세를 만든다: 기본 자세에서 영공간 방향으로 크게 민다
    m, d = raw.sim.model._model, raw.sim.data._data
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jp, jr, site)
    J = np.vstack([jp[:, rb._ref_joint_vel_indexes], jr[:, rb._ref_joint_vel_indexes]])
    n = np.linalg.svd(J)[2][-1]
    d.qpos[qi] = rest + 0.3 * n / np.abs(n).max()
    mujoco.mj_forward(m, d)
    p0 = d.site_xpos[site].copy()

    monkeypatch.setattr(IKActionEnv, "_POSTURE_K", 0.0)
    q_off = ik.joint_target(np.zeros(7))
    monkeypatch.setattr(IKActionEnv, "_POSTURE_K", 0.2)
    q_on = ik.joint_target(np.zeros(7))

    assert np.linalg.norm(q_on - rest) < np.linalg.norm(q_off - rest) - 0.01
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    d2.qpos[qi] = q_on
    mujoco.mj_kinematics(m, d2)
    assert np.linalg.norm(d2.site_xpos[site] - p0) < 0.005
