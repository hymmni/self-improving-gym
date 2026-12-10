"""사람이 실패를 "판단"만 하면, 실제 수습은 룰 기반 오라클이 끝까지 해내는 개입.

KeyboardIntervention(runners/intervention_rollout.py — robosuite Keyboard device로 사람이
로봇을 직접 몬다)과 다르다. 여기선 사람이 조종하지 않는다 — 트리거 시점만 사람이 정하고,
그 뒤로는 SquareAssemblyOracle(runners/square_oracle.py)이 sim의 특권 정보를 읽어 너트를
peg에 꽂을 때까지 제어한다. 그래서 pynput/robosuite Keyboard device가 필요 없다 — 이미
화면에 띄우는 뷰어 창의 키 입력(cv2.waitKey)만으로 충분하다.

한 번 트리거되면 에피소드가 끝날 때까지(성공/포기/max_steps) 오라클이 잡고 있는다.
"실패했다 싶으면 그 에피소드는 스크립트가 성공시켜서 성공 데모로 저장한다"가 목적이라
정책에 제어를 돌려주지 않는다. 포기하려면 종료 키.

collect_episode(runners/intervention_rollout.py)의 세 콜백 계약에 이 클래스 하나로 꽂는다:
  render_fn=lambda ...: interv.render(frame)  (프레임 표시 + 트리거/종료 키 감지)
  intervention_fn=interv                      (트리거 이후 오라클 액션 반환)
  should_end_fn=interv.should_end             (종료 키)

트리거는 render()(env.step 이후, obs_raw_{t+1} 시점)에서 걸리고, 실제 오라클 액션은 다음
스텝의 intervention_fn(step+1, ...)부터 나간다 — collect_episode 루프 순서(intervention_fn
-> env.step -> render_fn) 그대로다.
"""

import json

import numpy as np


def open_window(window_name="rollout"):
    """빈 창을 미리 띄워 cv2(Qt/xcb)의 X 연결을 먼저 확립한다.

    **robosuite/robomimic을 끌어오는 임포트(즉 이 프로젝트의 factory/task_utils/
    intervention_rollout)보다 먼저 호출해야 한다.** 순서가 반대면 첫 `cv2.imshow`가 Qt/xcb의
    확장 질의(`xcb_shm_query_version`)에서 응답을 영영 못 받고 메인 스레드가 멈춘다 —
    NVIDIA EGL/GL 라이브러리가 먼저 로드되면 Xlib 잠금이 꼬이는 것으로 보인다.

    2026-09-12 서버에서 이분 탐색으로 확인(ssh -X/RustDesk 어느 화면이든 동일하게 재현):
    최소 프로세스·torch CUDA·`import robosuite`·`import robomimic`까지는 전부 정상,
    이 프로젝트 모듈 임포트 후 imshow에서 정지, 창을 먼저 열면 그 뒤 전부 정상.
    """
    import cv2

    # GUI_NORMAL: Qt 툴바/상태바 없는 창. expanded 모드는 휠을 창 확대에 써버려서 텔레옵 휠이 먹혔다.
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.imshow(window_name, np.zeros((10, 10, 3), dtype=np.uint8))
    cv2.waitKey(1)


class ScriptedFailureIntervention:
    """트리거 키 -> 오라클이 에피소드를 성공까지 끌고 간다.

    Args:
        oracle: `(step, obs_raw) -> action` 콜러블(SquareAssemblyOracle). `reset()`이 있으면
            에피소드마다 같이 리셋한다.
        trigger_key (str): 오라클에 넘기는 키(기본 "s").
        quit_key (str): 에피소드 포기 키(기본 "q").
        window_name (str): cv2 창 이름.
        random_delay (bool): 트리거 스텝 t_press에서 d ~ U{0..max_steps−t_press−1}를 뽑아 t0 = t_press+d에 넘긴다
            (그동안 정책이 계속 몬다, 지연 중 다시 누르면 취소). 기록 형식은 MouseTeleopIntervention.delay_record와 같다.
        max_steps (int | None): random_delay의 정책 스텝 한도.
        oracle_max_steps (int | None): 넘겨받은 뒤 오라클 스텝 한도(넘으면 should_end) — 지연 수집은 정책 구간에만
            max_steps가 걸려서 오라클이 못 끝내면 끝없이 돈다.
    """

    def __init__(self, oracle, trigger_key="s", quit_key="q", window_name="rollout",
                 random_delay=False, max_steps=None, oracle_max_steps=None):
        if random_delay and max_steps is None:
            raise ValueError("random_delay는 max_steps가 있어야 한다 — 지연을 남은 스텝 안에서 뽑는다")
        self.random_delay, self.max_steps, self.oracle_max_steps = random_delay, max_steps, oracle_max_steps
        self.oracle = oracle
        self.trigger_key = ord(trigger_key)
        self.quit_key = ord(quit_key)
        self.window_name = window_name
        self.redo_label = None   # 다시 모을 수 있는 바로 전 에피소드 설명(수집기가 채움) — None이면 없음
        self.reset(reset_oracle=False)

    def reset(self, reset_oracle=True):
        """에피소드 시작마다 호출한다(collect_episode는 이 객체를 자동 리셋하지 않는다)."""
        self._active = False
        self._quit_requested = False
        self._confirm_redo = self.redo_requested = False   # [u] → Enter: 바로 전 에피소드를 지우고 그 시작 상태에서 다시
        self.num_triggers = 0  # 진단/로그용
        self._next_step = 0    # 지금 트리거하면 개입이 시작될 스텝(t_press)
        self._oracle_steps = 0
        self._delay_req = None
        self._rewind_to = None   # [r]: 마지막 트리거 스텝 t_press로 되감고 지연을 새로 뽑는다
        self.delay_events = []
        self.delay_seed = int(np.random.SeedSequence().entropy % 2**32)
        self._rng = np.random.default_rng(self.delay_seed)
        if reset_oracle and hasattr(self.oracle, "reset"):
            self.oracle.reset()

    def trigger(self):
        if self._active:
            return
        if self._delay_req is not None:   # 지연 중 다시 누르면 취소
            self._delay_req["status"], self._delay_req = "cancelled", None
            return
        if self.random_delay:
            t, R = self._next_step, max(1, self.max_steps - self._next_step)
            d = int(self._rng.integers(0, R))
            self._delay_req = {"t_press": t, "d": d, "t0": t + d, "max_delay": R - 1, "status": "pending"}
            self.delay_events.append(self._delay_req)
        else:
            self._active = True
            self.num_triggers += 1

    @property
    def fast_forward(self):
        """지연 개입을 기다리는 동안은 collect_episode가 control_fps 페이싱을 건너뛴다(빨리감기)."""
        return self._delay_req is not None

    def retry(self):
        """[r]: 넘겨받은 개입을 버리고 버튼 누른 시점 t_press로 되감는다(random_delay 전용).

        같은 상태에서 오라클은 같은 결과를 내므로 t0가 아니라 t_press로 돌아가 d를 새로 뽑는다.
        """
        # 오라클이 넘겨받은 뒤에만 — 지연 중에 누르면 매번 t_press로 다시 돌아가 정책이 안 움직이는 것처럼 보였다(2026-12-10)
        ev = [e for e in self.delay_events if e["status"] == "taken"]
        if self.random_delay and self._active and ev:
            self._rewind_to = ev[-1]["t_press"]

    def pop_rewind(self, step):
        """make_recorder 계약: 되감을 스텝(없으면 None). 오라클·지연 상태도 t_press 시점으로 돌린다."""
        t, self._rewind_to = self._rewind_to, None
        if t is None or t >= step:
            return None
        for e in self.delay_events:
            if e["status"] in ("taken", "pending"):
                e["status"] = "retried"
        self._delay_req, self._active, self._oracle_steps = None, False, 0
        if hasattr(self.oracle, "reset"):
            self.oracle.reset()
        self._next_step = t
        self.trigger()   # 같은 t_press에서 d를 새로 뽑는다
        return t

    def should_end(self):
        # 오라클이 물리 엔진 끼임을 감지하면 더 돌릴 이유가 없다 — 수집 스크립트가 이 에피소드를 버리고 다시 돈다
        over = self.oracle_max_steps is not None and self._oracle_steps >= self.oracle_max_steps
        gave_up = getattr(self.oracle, "phase", None) == "give_up"   # 너트에 팔이 닿지 않는다 — 기다려도 안 움직인다
        return self._quit_requested or self.redo_requested or over or gave_up or bool(getattr(self.oracle, "glitch", False))

    def __call__(self, step, obs_raw):
        """intervention_fn 계약: action(ndarray) 또는 None(정책이 실행)."""
        self._next_step = step + 1
        if self._delay_req is not None and step >= self._delay_req["t0"]:   # 지연이 끝났다 — 넘긴다
            self._delay_req["status"], self._delay_req = "taken", None
            self._active = True
            self.num_triggers += 1
        if not self._active:
            return None
        self._oracle_steps += 1
        return self.oracle(step, obs_raw)

    def delay_record(self):
        """에피소드 attrs로 남길 랜덤 지연 기록(MouseTeleopIntervention.delay_record와 같은 키, t_force는 늘 -1)."""
        ev = [e for e in self.delay_events if e["status"] in ("taken", "pending")]
        last = ev[-1] if ev else None
        return {
            "intv_random_delay": True, "intv_oracle": True, "delay_seed": self.delay_seed,
            "t_press": last["t_press"] if last else -1, "delay_d": last["d"] if last else -1,
            "max_delay": last["max_delay"] if last else -1,
            "t0": last["t0"] if last and last["status"] == "taken" else -1,
            "ended_during_delay": bool(last and last["status"] == "pending"),
            "t_force": -1, "delay_events": json.dumps(self.delay_events),
        }

    def _handle_key(self, key):
        """키 코드 -> 상태 갱신. cv2 의존 없이 테스트 가능하게 render()에서 분리."""
        if self._confirm_redo and key != 255:   # 확인 대기 중: Enter면 다시 모으기, 다른 키는 취소
            self._confirm_redo = False
            self.redo_requested = key in (10, 13)
            return
        if key == ord("u") and self.redo_label is not None:
            self._confirm_redo = True
        elif key == self.trigger_key:
            self.trigger()
        elif key == self.quit_key:
            self._quit_requested = True
        elif key == ord("r"):
            self.retry()

    def render(self, frame):
        """render_fn 계약: 프레임을 화면에 띄우고 키 입력을 감지한다. False 반환 시 에피소드 종료.

        frame은 HWC uint8 RGB(정책 입력과 무관한 표시 전용 고해상도 렌더 — 호출부가
        env.render(mode="rgb_array", height=..., width=...)로 만들어 넘긴다).
        """
        import cv2

        bgr = np.ascontiguousarray(np.asarray(frame)[:, :, ::-1])

        status = (f"ORACLE:{getattr(self.oracle, 'phase', '?')}" if self._active
                  else "TAKEOVER PENDING" if self._delay_req is not None else "policy")   # 남은 지연은 안 보여 준다
        color = (0, 0, 255) if self._active else (0, 165, 255) if self._delay_req is not None else (0, 200, 0)
        cv2.putText(bgr, status, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(
            bgr, f"[{chr(self.trigger_key)}]=let the script finish it  [{chr(self.quit_key)}]=give up"
            + ("  [r]=retry from press" if self.random_delay else "")
            + ("  [u]=redo previous" if self.redo_label is not None else ""),
            (8, bgr.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )
        if self._confirm_redo:
            cv2.putText(bgr, f"Enter: delete {self.redo_label} and collect it again (other key: cancel)",
                        (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow(self.window_name, bgr)

        self._handle_key(cv2.waitKey(1) & 0xFF)
        return not (self._quit_requested or self.redo_requested)

    def close(self):
        import cv2

        cv2.destroyWindow(self.window_name)
