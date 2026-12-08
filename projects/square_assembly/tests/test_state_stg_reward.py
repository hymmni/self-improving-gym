"""StateStgReward — 손끝 lowdim 9 + 너트 sim 상태 7(16차원)으로 과거 W스텝 안 K장을 이어 붙여 현재 d를 내는 특권 상태 STG 보상."""

import numpy as np
import torch

from square_assembly.policies.diffusion.rv_stg_reward import RvMlpHead, StateStgReward, state_feat

LOW = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]


def test_state_feat_order():
    low = np.arange(9, dtype=np.float32)
    sim = 100 + np.arange(45, dtype=np.float32)
    np.testing.assert_array_equal(state_feat(low, sim), np.r_[low, sim[10:17]])
    # (T, ...) 배치도 같은 규칙
    np.testing.assert_array_equal(state_feat(np.stack([low, low]), np.stack([sim, sim]))[1], np.r_[low, sim[10:17]])


class _Sim:
    def __init__(self, s):
        self.s = s

    def get_state(self):
        class _S:
            def __init__(s, v):
                s.v = v

            def flatten(s):
                return s.v
        return _S(self.s)


class _FakeEnv:
    """robomimic 래퍼 -> robosuite env 모양. sim은 매번 새로 읽어야 하므로 프레임마다 새 _Sim을 붙인다."""

    def __init__(self, states):
        self.states, self.t = states, 0
        self.env = type("Raw", (), {})()
        self.advance(0)

    def advance(self, t):
        self.t = t
        self.env.sim = _Sim(self.states[t])


def _ckpt(tmp_path, K=8, W=96, nb=522):
    torch.manual_seed(0)
    head = RvMlpHead(in_dim=16, K=K, num_bins=nb, W=W, hidden=256)
    rng = np.random.default_rng(0)
    mu, sd = rng.normal(size=16).astype(np.float32), (1 + rng.random(16)).astype(np.float32)
    ck = {"kind": "rv_state", "K": K, "W": W, "num_bins": nb, "hidden": 256,
          "offsets": [int(o) for o in np.round(np.linspace(W, 0, K))], "mu": mu, "sd": sd, "state": head.state_dict()}
    path = tmp_path / "state.pt"
    torch.save(ck, path)
    return path, ck, head


def test_state_reward_matches_offline(tmp_path):
    path, ck, head = _ckpt(tmp_path)
    rng = np.random.default_rng(1)
    T = 20
    low, states = rng.normal(size=(T, 9)).astype(np.float32), rng.normal(size=(T, 45))
    env = _FakeEnv(states)
    r = StateStgReward(path, normalizer=None, device="cpu")
    r.reset(); r.bind_env(env)
    dw = []
    for t in range(T):
        env.advance(t)
        r.observe({k: v for k, v in zip(LOW, np.split(low[t], [3, 7]))})
        dw.append(r.d().item())
    x = torch.tensor((state_feat(low, states).astype(np.float32) - ck["mu"]) / ck["sd"])
    ti = np.clip(np.arange(T)[:, None] - np.array(ck["offsets"])[None], 0, None)
    with torch.no_grad():
        p = head(x[ti])[:, -1].softmax(-1)
    do = (p * torch.arange(522.0)).sum(-1).numpy()
    assert np.abs(np.array(dw) - do).max() < 1e-4
    assert r.dist().shape == (522,) and abs(float(r.dist().sum()) - 1) < 1e-4


def test_load_dispatch_rv_state(tmp_path):
    from square_assembly.policies.diffusion.vip_stg_reward import load_stg_reward
    path, _, _ = _ckpt(tmp_path)
    r = load_stg_reward(str(path), None, statistic="mean", cvar_alpha=0.8, device="cpu")
    assert isinstance(r, StateStgReward)
