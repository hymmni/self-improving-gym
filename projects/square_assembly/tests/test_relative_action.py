"""UMI식 상대 궤적 액션(utils/relative_action.py, 2026-12-04) 왕복 검증."""

import numpy as np
from scipy.spatial.transform import Rotation

from square_assembly.envs.robomimic.factory import rot6d_to_matrix
from square_assembly.utils.relative_action import delta_to_target, from_relative, window_relative

_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])


def test_relative_roundtrip_recovers_world_targets():
    """상대 액션을 같은 기준 자세로 되돌리면 delta가 뜻하던 월드 목표가 그대로 나온다."""
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(9, 3)) * 0.1
    quat = Rotation.random(9, random_state=1).as_quat()
    act = np.concatenate([rng.uniform(-1, 1, (9, 6)), np.sign(rng.normal(size=(9, 1)))], axis=1)
    rel = window_relative(pos, quat, act, 1, _SCALE)
    world = from_relative(pos[1], Rotation.from_quat(quat[1]).as_matrix(), rel)
    p, R = delta_to_target(pos[1:], quat[1:], act[1:], _SCALE)
    np.testing.assert_allclose(world[:, :3], p, atol=1e-9)
    np.testing.assert_allclose(np.stack([rot6d_to_matrix(r) for r in world[:, 3:9]]), R, atol=1e-9)
    np.testing.assert_allclose(world[:, 9], act[1:, 6])


def test_relative_action_is_invariant_to_where_the_motion_happens():
    """같은 손 기준 동작이면 작업 공간 어디서(기준 자세를 통째로 옮기고 돌려도) 같은 상대 액션 — UMI가 노린 성질."""
    rng = np.random.default_rng(2)
    pos = rng.normal(size=(4, 3)) * 0.1
    quat = Rotation.random(4, random_state=3).as_quat()
    act = np.concatenate([np.zeros((4, 3)), rng.uniform(-1, 1, (4, 3)) * 0, np.ones((4, 1))], axis=1)
    act[:, :3] = rng.uniform(-1, 1, (4, 3))
    G = Rotation.from_euler("z", 0.7)
    # 위치 delta는 월드 기준이라 같이 돌려야 같은 손 기준 동작이 된다(회전 delta는 0)
    act2 = act.copy(); act2[:, :3] = G.apply(act[:, :3])
    a = window_relative(pos, quat, act, 0, _SCALE)
    b = window_relative(G.apply(pos) + [0.3, -0.2, 0.1], (G * Rotation.from_quat(quat)).as_quat(), act2, 0, _SCALE)
    np.testing.assert_allclose(a, b, atol=1e-9)
