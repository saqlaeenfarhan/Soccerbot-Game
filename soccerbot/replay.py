"""Circular state recorder for instant slow-motion 3D goal replays."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

from panda3d.core import LQuaternionf, Point3


@dataclass
class ReplayFrame:
    t: float
    pos_a: Point3
    quat_a: LQuaternionf
    pos_b: Point3
    quat_b: LQuaternionf
    ball_pos: Point3
    ball_quat: LQuaternionf
    spin_al: float = 0.0
    spin_ar: float = 0.0
    spin_bl: float = 0.0
    spin_br: float = 0.0


class GoalReplayRecorder:
    """Records ~4.5 seconds of 60 Hz poses and plays back goals in 0.38x slow motion."""

    def __init__(self, max_seconds: float = 4.5, sample_hz: float = 60.0) -> None:
        self.sample_dt = 1.0 / sample_hz
        self.buffer: Deque[ReplayFrame] = deque(maxlen=int(max_seconds * sample_hz))
        self._accum: float = 0.0
        self._sim_t: float = 0.0

        self.active: bool = False
        self.clip: List[ReplayFrame] = []
        self.playback_idx: float = 0.0
        self.slowmo_factor: float = 0.38

    def clear(self) -> None:
        self.buffer.clear()
        self.clip.clear()
        self.active = False
        self.playback_idx = 0.0

    def record(
        self,
        dt: float,
        bot_a_np,
        bot_b_np,
        ball_np,
        wheel_spins: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ) -> None:
        if self.active:
            return
        self._sim_t += dt
        self._accum += dt
        if self._accum < self.sample_dt:
            return
        self._accum = 0.0
        self.buffer.append(
            ReplayFrame(
                t=self._sim_t,
                pos_a=Point3(bot_a_np.getPos()),
                quat_a=LQuaternionf(bot_a_np.getQuat()),
                pos_b=Point3(bot_b_np.getPos()),
                quat_b=LQuaternionf(bot_b_np.getQuat()),
                ball_pos=Point3(ball_np.getPos()),
                ball_quat=LQuaternionf(ball_np.getQuat()),
                spin_al=wheel_spins[0],
                spin_ar=wheel_spins[1],
                spin_bl=wheel_spins[2],
                spin_br=wheel_spins[3],
            )
        )

    def start_playback(self) -> bool:
        if len(self.buffer) < 12:
            return False
        # Use last ~3.4 seconds leading up to and including the goal
        frames = list(self.buffer)
        keep = min(len(frames), int(3.4 / self.sample_dt))
        self.clip = frames[-keep:]
        self.playback_idx = 0.0
        self.active = True
        return True

    def stop_playback(self) -> None:
        self.active = False
        self.clip.clear()
        self.buffer.clear()

    def step_playback(self, dt: float) -> Optional[ReplayFrame]:
        """Advance slow-motion playback; returns current frame or None when finished."""
        if not self.active or not self.clip:
            return None
        self.playback_idx += (dt / self.sample_dt) * self.slowmo_factor
        idx = int(self.playback_idx)
        if idx >= len(self.clip):
            self.stop_playback()
            return None
        return self.clip[idx]
