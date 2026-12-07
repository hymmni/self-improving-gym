"""UMI식 상대 궤적 액션(Chi et al. 2024, Universal Manipulation Interface) — 2026-12-04.

청크 안 k번째 액션 = 청크 시작(지금 관측) 손끝 자세 기준의 목표 자세: 위치는 시작 손끝 좌표계로 적은 R0ᵀ(p_k − p0),
회전은 R0ᵀR_k(rot6d, 회전행렬 앞 두 행 — factory.rot6d_to_matrix와 같은 규약), 그리퍼는 그대로 → 10차원.
delta 액션은 매 스텝 그 순간 손끝 기준이라 청크를 열린 루프로 실행하면 추종 오차가 쌓이지만, 상대 궤적은 한 기준점에서
적은 목표라 쌓이지 않고(청크 안에선 절대 목표와 같다) 작업 공간 위치에도 덜 묶인다.

기록 데이터는 OSC delta(goal_update_mode="achieved", world 기준)라 목표 자세 = 그 스텝 손끝 + scale*delta
(위치는 더하고, 회전은 R(scale*drot) @ R_cur — robosuite set_goal_orientation). 실행 때는 from_relative로 월드 목표
(pos3 + rot6d + gripper)를 만들고 AbsRot6dActionEnv가 그 스텝의 delta로 바꿔 넣는다.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def delta_to_target(pos, quat_xyzw, action, scale):
    """(N,3) 손끝 위치, (N,4) 쿼터니언(xyzw, robosuite obs 규약), (N,7) delta 액션, (6,) 스케일 → 목표 (N,3), (N,3,3)."""
    a = np.asarray(action, dtype=np.float64)
    p = np.asarray(pos, dtype=np.float64) + a[:, :3] * scale[:3]
    R = Rotation.from_rotvec(a[:, 3:6] * scale[3:6]).as_matrix() @ Rotation.from_quat(quat_xyzw).as_matrix()
    return p, R


def to_relative(p0, R0, p, R, gripper):
    """기준 자세 (3,), (3,3)와 목표 (K,3), (K,3,3), 그리퍼 (K,) → 상대 액션 (K,10)."""
    pos = (np.asarray(p) - p0) @ R0          # 각 행에 R0ᵀ 곱한 것과 같다
    rot = np.einsum("ji,kjl->kil", R0, R)    # R0ᵀ R_k
    return np.concatenate([pos, rot[:, :2, :].reshape(-1, 6), np.asarray(gripper)[:, None]], axis=1)


def from_relative(p0, R0, rel):
    """상대 액션 (K,10) → 월드 목표 액션 (K,10) = pos3 + rot6d(행 두 개) + gripper (AbsRot6dActionEnv 입력)."""
    from square_assembly.envs.robomimic.factory import rot6d_to_matrix

    rel = np.asarray(rel, dtype=np.float64)
    pos = p0 + rel[:, :3] @ R0.T
    rot = np.stack([R0 @ rot6d_to_matrix(r) for r in rel[:, 3:9]])
    return np.concatenate([pos, rot[:, :2, :].reshape(-1, 6), rel[:, 9:]], axis=1)


def window_relative(pos, quat_xyzw, actions, ref, scale):
    """한 윈도우: 프레임별 손끝 자세·delta 액션 (W,...)에서 ref 프레임 기준 상대 액션 (W-ref, 10)."""
    p, R = delta_to_target(pos[ref:], quat_xyzw[ref:], actions[ref:], scale)
    R0 = Rotation.from_quat(quat_xyzw[ref]).as_matrix()
    return to_relative(np.asarray(pos[ref], dtype=np.float64), R0, p, R, np.asarray(actions)[ref:, 6])


def compute_relative_action_stats(hdf5_path, pred_horizon, scale):
    """모든 데모·모든 시작 프레임 t의 청크(t..t+Tp-1, 끝은 마지막 프레임 반복 — 데이터셋 패딩과 같다)에서 min/max."""
    import h5py

    lo, hi = None, None
    with h5py.File(hdf5_path, "r") as f:
        for demo in f["data"].values():
            pos, quat, act = demo["obs/robot0_eef_pos"][()], demo["obs/robot0_eef_quat"][()], demo["actions"][()]
            p, R = delta_to_target(pos, quat, act, scale)
            R0s = Rotation.from_quat(quat).as_matrix()
            n = len(act)
            for k in range(pred_horizon):
                j = np.minimum(np.arange(n) + k, n - 1)
                d = p[j] - pos
                rel_pos = np.einsum("nji,nj->ni", R0s, d)
                rel_rot = np.einsum("nji,njl->nil", R0s, R[j])[:, :2, :].reshape(n, 6)
                x = np.concatenate([rel_pos, rel_rot, act[j, 6:7]], axis=1)
                lo = x.min(0) if lo is None else np.minimum(lo, x.min(0))
                hi = x.max(0) if hi is None else np.maximum(hi, x.max(0))
    return {"min": lo.tolist(), "max": hi.tolist()}


def controller_scale(task_cfg):
    """task.env_kwargs의 OSC output_max(위치 3, 회전 3) — delta 1.0이 몇 m/rad인지."""
    from square_assembly.envs.robomimic.factory import IK_ACTION_SCALE

    ctrl = task_cfg.env_kwargs.controller_configs.body_parts.right
    if ctrl.type == "JOINT_POSITION":   # IKActionEnv — 액션은 OSC와 같은 뜻의 손끝 delta
        return IK_ACTION_SCALE.copy()
    return np.abs(np.asarray(ctrl.output_max, dtype=np.float64)) / np.abs(np.asarray(ctrl.input_max, dtype=np.float64))
