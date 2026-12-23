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

    @staticmethod
    def _nlerp_quat(qa: LQuaternionf, qb: LQuaternionf, alpha: float) -> LQuaternionf:
        """Shortest-arc normalized linear interpolation between two orientations."""
        dot = qa.getR() * qb.getR() + qa.getI() * qb.getI() + qa.getJ() * qb.getJ() + qa.getK() * qb.getK()
        sign = -1.0 if dot < 0.0 else 1.0
        inv = 1.0 - alpha
        out = LQuaternionf(
            qa.getR() * inv + qb.getR() * sign * alpha,
            qa.getI() * inv + qb.getI() * sign * alpha,
            qa.getJ() * inv + qb.getJ() * sign * alpha,
            qa.getK() * inv + qb.getK() * sign * alpha,
        )
        out.normalize()
        return out

    def step_playback(self, dt: float) -> Optional[ReplayFrame]:
        """Advance slow-motion playback with smooth pose interpolation; returns None when finished."""
        if not self.active or not self.clip:
            return None
        self.playback_idx += (dt / self.sample_dt) * self.slowmo_factor
        idx = int(self.playback_idx)
        if idx >= len(self.clip):
            self.stop_playback()
            return None
        f0 = self.clip[idx]
        if idx + 1 >= len(self.clip):
            return f0
        frac = self.playback_idx - idx
        if frac <= 1e-4:
            return f0
        f1 = self.clip[idx + 1]
        return ReplayFrame(
            t=f0.t + (f1.t - f0.t) * frac,
            pos_a=f0.pos_a + (f1.pos_a - f0.pos_a) * frac,
            quat_a=self._nlerp_quat(f0.quat_a, f1.quat_a, frac),
            pos_b=f0.pos_b + (f1.pos_b - f0.pos_b) * frac,
            quat_b=self._nlerp_quat(f0.quat_b, f1.quat_b, frac),
            ball_pos=f0.ball_pos + (f1.ball_pos - f0.ball_pos) * frac,
            ball_quat=self._nlerp_quat(f0.ball_quat, f1.ball_quat, frac),
            spin_al=f0.spin_al + (f1.spin_al - f0.spin_al) * frac,
            spin_ar=f0.spin_ar + (f1.spin_ar - f0.spin_ar) * frac,
            spin_bl=f0.spin_bl + (f1.spin_bl - f0.spin_bl) * frac,
            spin_br=f0.spin_br + (f1.spin_br - f0.spin_br) * frac,
        )
