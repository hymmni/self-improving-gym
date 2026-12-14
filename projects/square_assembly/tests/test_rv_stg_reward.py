"""RvStgReward — 과거 W스텝 안 K장(고정 간격)을 이어 붙여 현재 프레임 d를 내는 단독 STG 보상. 사전학습 VIP 없이 가짜 인코더로 돈다."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from square_assembly.policies.diffusion.rv_stg_reward import RvMlpHead, RvStgReward

RGB = ["agentview_image", "robot0_eye_in_hand_image"]


class _FakeEncoder(nn.Module):
    """(N,3,224,224) 0–255 -> (N,2): 채널 평균과 좌상단 픽셀 — 프레임마다 다른 결정론적 특징."""

    def forward(self, x):
        return torch.stack([x.mean((1, 2, 3)), x[:, 0, 0, 0]], -1)


def _ckpt(tmp_path, K=3, W=4, nb=5):
    torch.manual_seed(0)
    head = RvMlpHead(in_dim=4, K=K, num_bins=nb, W=W, hidden=8)
    ck = {"kind": "rv_mlp", "K": K, "W": W, "num_bins": nb, "hidden": 8, "offsets": [4, 2, 0],
          "mu": np.zeros(4, np.float32), "sd": np.ones(4, np.float32), "state": head.state_dict(),
          "rgb_keys": RGB, "crop": 76, "size": 224}
    path = tmp_path / "rv.pt"
    torch.save(ck, path)
    return path, head


def _obs(v):
    """env 관측처럼 CHW 0~1 float 이미지, 프레임마다 값이 다르게."""
    return {k: np.full((3, 84, 84), (v + i) / 255.0, np.float32) for i, k in enumerate(RGB)}


def test_d_uses_frames_at_the_fixed_offsets_clipped_at_episode_start(tmp_path):
    path, head = _ckpt(tmp_path)
    r = RvStgReward(path, normalizer=None, device="cpu", encoder=_FakeEncoder())
    r.reset()
    frames = [_obs(10 * t) for t in range(6)]
    got = []
    for f in frames:
        r.observe(f)
        got.append(r.d(None).item())

    def manual(t):
        idx = [max(t - o, 0) for o in (4, 2, 0)]
        feats = torch.tensor(np.stack([r._feat(i) for i in idx]), dtype=torch.float32)
        logits = head.abs(head.body(feats.reshape(1, -1))).view(1, 3, 5)[0, -1]
        return float((logits.softmax(-1) * torch.arange(5.0)).sum())

    assert got[1] == pytest.approx(manual(1), abs=1e-5)   # 앞쪽은 0번 프레임으로 채운다
    assert got[5] == pytest.approx(manual(5), abs=1e-5)   # 프레임 1, 3, 5
    assert got[5] != pytest.approx(got[4], abs=1e-6)


def test_reset_clears_the_history_between_episodes(tmp_path):
    path, _ = _ckpt(tmp_path)
    r = RvStgReward(path, normalizer=None, device="cpu", encoder=_FakeEncoder())
    r.reset(); [r.observe(_obs(v)) for v in (50, 60, 70)]
    r.reset(); r.observe(_obs(0))
    fresh = RvStgReward(path, normalizer=None, device="cpu", encoder=_FakeEncoder())
    fresh.reset(); fresh.observe(_obs(0))
    assert r.d(None).item() == pytest.approx(fresh.d(None).item(), abs=1e-6)


def test_load_stg_reward_dispatches_rv_checkpoints(tmp_path):
    from square_assembly.policies.diffusion.vip_stg_reward import load_stg_reward
    path, _ = _ckpt(tmp_path)
    r = load_stg_reward(str(path), None, statistic="mean", cvar_alpha=0.8, device="cpu", encoder=_FakeEncoder())
    assert isinstance(r, RvStgReward) and r.rgb_keys == RGB
