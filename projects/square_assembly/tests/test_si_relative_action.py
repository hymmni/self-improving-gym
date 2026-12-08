"""DPPO 수집(collect_episode_si)이 상대 궤적 청크를 청크 시작 손끝 자세 기준 월드 목표로 바꿔 실행하는지 확인."""
from types import SimpleNamespace

import numpy as np
import torch

from square_assembly.scripts import train_si

AH, TP, DA = 3, 4, 10


class FakeEnv:
    def __init__(self):
        self.x = 0.0
        self.env = SimpleNamespace()      # nuts 없음 -> 파지 추적 생략
        self.actions = []

    def _obs(self):
        return {"robot0_eef_pos": np.array([self.x, 0.0, 0.0]), "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0])}

    def reset(self):
        return self._obs()

    def step(self, action):
        self.actions.append(np.asarray(action))
        self.x += 0.01
        return self._obs(), 0.0, False, {}

    def is_success(self):
        return {"task": False}


def test_collect_uses_chunk_start_pose(monkeypatch):
    monkeypatch.setattr(train_si, "_build_obs_batch", lambda *a, **k: {})
    rel = torch.zeros(TP, DA)
    rel[:, 3:9] = torch.tensor([1.0, 0, 0, 0, 1.0, 0])   # 단위 회전, 위치 이동 0
    policy = SimpleNamespace(
        relative_action=True, num_inference_steps=1, unet=None,
        get_global_cond=lambda obs: torch.zeros(1, 2),
        inference_scheduler=SimpleNamespace(set_timesteps=lambda *a, **k: None),
    )
    ddpo_fns = SimpleNamespace(sample_with_trace=lambda *a, **k: (rel[None], torch.zeros(2, 1, TP, DA)))
    normalizer = SimpleNamespace(unnormalize_action=lambda x: x)
    dstg = SimpleNamespace(d=lambda obs: torch.zeros(1))
    env = FakeEnv()
    train_si.collect_episode_si(
        env, policy, ddpo_fns, dstg, normalizer, [], [], 1, AH, TP, DA, 2 * AH, "cpu", 0.99,
        None, "env")
    pos = np.array([a[:3] for a in env.actions])
    assert len(pos) == 2 * AH
    np.testing.assert_allclose(pos[:AH, 0], 0.0, atol=1e-6)            # 첫 청크: 시작 위치
    np.testing.assert_allclose(pos[AH:, 0], AH * 0.01, atol=1e-6)      # 둘째 청크: 둘째 청크 시작 위치
