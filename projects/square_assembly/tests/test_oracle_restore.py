"""저장된 sim 상태를 그대로 되살리는지 — 쥐고 있던 너트를 복원 뒤에도 계속 쥐어야 한다."""

import os

import numpy as np
import pytest

pytest.importorskip("robosuite")
DEMO = "data/square_quest_random30.hdf5"
TASK_FROM = "outputs/square_quest_20261204/random30_rel_e500/policy_epoch500.pt"
pytestmark = pytest.mark.skipif(not (os.path.exists(DEMO) and os.path.exists(TASK_FROM)), reason="기록된 시연/체크포인트 없음")


def test_restore_keeps_held_nut():
    import h5py

    from square_assembly.runners.square_oracle import _GRIPPER_CLOSE, restore_exact
    from square_assembly.scripts.branch_rollout import grasp_part
    from square_assembly.scripts.oracle_steps_to_go import make_oracle_env, oracle_task

    with h5py.File(DEMO) as h:
        states, actions = h["data/demo_0/states"][()], h["data/demo_0/actions"][()]
    env = make_oracle_env(oracle_task(TASK_FROM))
    raw = env.env
    t = None
    for i, st in enumerate(states):
        env.reset_to({"states": st})
        if grasp_part(raw) == "handle":
            t = i + 5
            break
    assert t is not None

    restore_exact(env, states[t], actions[:t])
    assert np.abs(raw.sim.get_state().flatten() - states[t]).max() < 1e-6
    # reset_to만 하면 그리퍼 누적 명령이 0으로 남는다 — 쥐던 손이 반쯤 열린 명령에서 출발한다
    grip = raw.robots[0].gripper[raw.robots[0].arms[0]]
    assert np.allclose(grip.current_action, [-1.0, 1.0])
    a = np.zeros(7)
    a[6] = _GRIPPER_CLOSE
    for _ in range(10):
        env.step(a)
    assert grasp_part(raw) == "handle"
