"""Synthesized competition audio (DC motor whine, metal/acrylic/wood impacts, wall scrape, whistle, horn)."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Dict

import numpy as np
from panda3d.core import Filename

SAMPLE_RATE = 22050


def _write_wav(path: Path, samples: np.ndarray) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _gen_motor_loop() -> np.ndarray:
    """Seamless 1.0s loop of brushed DC gearbox whine + low chassis hum."""
    dur = 1.0
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    sig = (
        0.38 * np.sin(2.0 * np.pi * 190.0 * t)
        + 0.24 * np.sin(2.0 * np.pi * 380.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 570.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 950.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 95.0 * t)
    )
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.035, len(t))
    return (sig + noise) * 0.45


def _gen_scrape_wood_loop() -> np.ndarray:
    """Seamless 0.8s loop of metal bracket grinding/sliding along wooden boundary board."""
    dur = 0.8
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(77)
    raw = rng.normal(0.0, 1.0, n)
    # Band-shaping via difference + smoothing to mimic rough wood-grain friction + metallic resonance
    diff = np.diff(raw, prepend=raw[-1])
    k = np.ones(5) / 5.0
    grain = np.convolve(diff, k, mode="same")
    # Subtle metallic chassis scrape harmonics (integer cycles over 0.8s -> multiples of 1.25 Hz)
    metal_ring = (
        0.22 * np.sin(2.0 * np.pi * 780.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1410.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 325.0 * t)
    )
    return (grain * 0.55 + metal_ring * 0.30) * 0.42


def _gen_whistle(duration: float, pulses: int = 1) -> np.ndarray:
    """Realistic pea-whistle trill (~2850 Hz modulated at ~38 Hz)."""
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    trill_f = 36.0
    freq_mod = 2820.0 + 135.0 * np.sin(2.0 * np.pi * trill_f * t)
    phase = 2.0 * np.pi * np.cumsum(freq_mod) / SAMPLE_RATE
    carrier = 0.70 * np.sin(phase) + 0.22 * np.sin(2.0 * phase)
    amp_trill = 0.72 + 0.28 * np.sin(2.0 * np.pi * trill_f * t + 0.4)

    env = np.ones(n)
    if pulses == 1:
        attack = max(1, int(0.025 * SAMPLE_RATE))
        release = max(1, int(0.06 * SAMPLE_RATE))
        env[:attack] = np.linspace(0.0, 1.0, attack)
        env[-release:] = np.linspace(1.0, 0.0, release)
    else:
        seg = n // pulses
        gap = int(0.06 * SAMPLE_RATE)
        env[:] = 0.0
        for p in range(pulses):
            s0 = p * seg
            s1 = min(n, (p + 1) * seg - gap)
            if s1 > s0 + 20:
                env[s0:s1] = 1.0
                a = min(int(0.02 * SAMPLE_RATE), (s1 - s0) // 3)
                env[s0 : s0 + a] = np.linspace(0.0, 1.0, a)
                env[s1 - a : s1] = np.linspace(1.0, 0.0, a)
    rng = np.random.default_rng(7)
    breath = rng.normal(0.0, 0.06, n)
    return (carrier * amp_trill + breath) * env * 0.65


def _gen_clang_metal(hard: bool = True) -> np.ndarray:
    """Crisp ringing metal-on-metal chassis clash (inharmonic steel/aluminum overtones)."""
    dur = 0.30 if hard else 0.18
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(301 if hard else 302)
    punch = rng.normal(0.0, 1.0, n) * np.exp(-t * 65.0) * 0.65
    # Inharmonic metallic ring modes
    ring = (
        0.42 * np.sin(2.0 * np.pi * 1160.0 * t) * np.exp(-t * 14.0)
        + 0.34 * np.sin(2.0 * np.pi * 1890.0 * t) * np.exp(-t * 18.0)
        + 0.25 * np.sin(2.0 * np.pi * 2740.0 * t) * np.exp(-t * 24.0)
        + 0.45 * np.sin(2.0 * np.pi * 195.0 * t) * np.exp(-t * 26.0)
    )
    return (ring + punch) * (0.85 if hard else 0.58)


def _gen_clack_acrylic() -> np.ndarray:
    """Sharp hollow acrylic/PVC composite clack."""
    dur = 0.14
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(303)
    snap = rng.normal(0.0, 1.0, n) * np.exp(-t * 80.0) * 0.45
    body = (
        0.55 * np.sin(2.0 * np.pi * 540.0 * t) * np.exp(-t * 32.0)
        + 0.35 * np.sin(2.0 * np.pi * 920.0 * t) * np.exp(-t * 42.0)
    )
    return (body + snap) * 0.68


def _gen_thud_wood() -> np.ndarray:
    """Warm resonant wooden boundary board thud when a bot rams the wall."""
    dur = 0.22
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(304)
    knock = rng.normal(0.0, 1.0, n) * np.exp(-t * 50.0) * 0.35
    wood_body = (
        0.65 * np.sin(2.0 * np.pi * 138.0 * t) * np.exp(-t * 20.0)
        + 0.38 * np.sin(2.0 * np.pi * 295.0 * t) * np.exp(-t * 26.0)
        + 0.18 * np.sin(2.0 * np.pi * 510.0 * t) * np.exp(-t * 38.0)
    )
    return (wood_body + knock) * 0.78


def _gen_ball_hit() -> np.ndarray:
    dur = 0.09
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    freq = 360.0 * np.exp(-t * 14.0) + 180.0
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.exp(-t * 42.0)
    return np.sin(phase) * env * 0.55


def _gen_goal_horn() -> np.ndarray:
    dur = 1.25
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    horn = (
        0.40 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 277.18 * t)
        + 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    )
    horn = np.tanh(horn * 1.8) * 0.55
    rng = np.random.default_rng(202)
    raw_noise = rng.normal(0.0, 0.25, n)
    kernel = np.ones(11) / 11.0
    crowd = np.convolve(raw_noise, kernel, mode="same")
    env = np.ones(n)
    a = int(0.05 * SAMPLE_RATE)
    r = int(0.35 * SAMPLE_RATE)
    env[:a] = np.linspace(0.0, 1.0, a)
    env[-r:] = np.linspace(1.0, 0.0, r)
    return (horn + crowd * 0.65) * env * 0.72


def _gen_foul_buzz() -> np.ndarray:
    dur = 0.42
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    sq = np.sign(np.sin(2.0 * np.pi * 145.0 * t)) * 0.4 + np.sin(2.0 * np.pi * 110.0 * t) * 0.4
    env = np.ones(n)
    r = int(0.08 * SAMPLE_RATE)
    env[-r:] = np.linspace(1.0, 0.0, r)
    return sq * env * 0.55


def _gen_repair_tick() -> np.ndarray:
    dur = 0.12
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    sig = np.sin(2.0 * np.pi * 880.0 * t) * np.exp(-t * 25.0)
    return sig * 0.45


def ensure_audio_assets(cache_dir: Path) -> Dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    generators = {
        "motor_loop": _gen_motor_loop,
        "scrape_wood_loop": _gen_scrape_wood_loop,
        "whistle_short": lambda: _gen_whistle(0.45, pulses=1),
        "whistle_double": lambda: _gen_whistle(0.75, pulses=2),
        "whistle_long": lambda: _gen_whistle(1.05, pulses=1),
        "impact_soft": lambda: _gen_clang_metal(hard=False),
        "impact_hard": lambda: _gen_clang_metal(hard=True),
        "clang_metal": lambda: _gen_clang_metal(hard=True),
        "clack_acrylic": _gen_clack_acrylic,
        "thud_wood": _gen_thud_wood,
        "ball_hit": _gen_ball_hit,
        "goal_horn": _gen_goal_horn,
        "foul_buzz": _gen_foul_buzz,
        "repair_tick": _gen_repair_tick,
    }
    paths: Dict[str, Path] = {}
    for name, fn in generators.items():
        fp = cache_dir / f"{name}.wav"
        if not fp.exists():
            _write_wav(fp, fn())
        paths[name] = fp
    return paths


class CompetitionAudio:
    """Manages Panda3D sound playback with dynamic RPM motor whine, wall scrape, and material impacts."""

    def __init__(self, base, cache_dir: Path) -> None:
        self.base = base
        self.enabled = True
        self.muted = False
        self.sfx: Dict[str, object] = {}
        self.motor_sounds: list = [None, None]
        self.scrape_sound = None
        self._last_impact_t = 0.0
        self._last_wall_t = 0.0
        self._last_ball_t = 0.0

        try:
            paths = ensure_audio_assets(cache_dir)
            for key, fp in paths.items():
                snd = base.loader.loadSfx(Filename.fromOsSpecific(str(fp)))
                if snd is not None:
                    self.sfx[key] = snd
            for i in range(2):
                msnd = base.loader.loadSfx(Filename.fromOsSpecific(str(paths["motor_loop"])))
                if msnd is not None:
                    msnd.setLoop(True)
                    msnd.setVolume(0.0)
                    msnd.play()
                    self.motor_sounds[i] = msnd
            ssnd = base.loader.loadSfx(Filename.fromOsSpecific(str(paths["scrape_wood_loop"])))
            if ssnd is not None:
                ssnd.setLoop(True)
                ssnd.setVolume(0.0)
                ssnd.play()
                self.scrape_sound = ssnd
        except Exception:
            self.enabled = False

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            self.silence_motors()
        return self.muted

    def silence_motors(self) -> None:
        for ms in self.motor_sounds:
            if ms is not None:
                ms.setVolume(0.0)
        if self.scrape_sound is not None:
            self.scrape_sound.setVolume(0.0)

    def update_motor(self, bot_idx: int, effort: float, speed_mps: float, voltage_v: float) -> None:
        if not self.enabled or self.muted:
            return
        ms = self.motor_sounds[bot_idx]
        if ms is None:
            return
        v_scale = 0.78 + 0.45 * ((voltage_v - 12.0) / 12.0)
        load = min(1.0, max(abs(effort), speed_mps / 2.6))
        pitch = (0.65 + 1.15 * load) * v_scale
        vol = 0.02 + 0.16 * load if load > 0.03 else 0.0
        ms.setPlayRate(max(0.45, min(2.4, pitch)))
        ms.setVolume(vol)

    def update_wall_scrape(self, max_slide_speed: float) -> None:
        """Modulate continuous metal-on-wood wall sliding sound."""
        if not self.enabled or self.muted or self.scrape_sound is None:
            return
        if max_slide_speed < 0.22:
            self.scrape_sound.setVolume(0.0)
            return
        intensity = min(1.0, (max_slide_speed - 0.20) / 1.8)
        self.scrape_sound.setVolume(0.05 + 0.34 * intensity)
        self.scrape_sound.setPlayRate(0.75 + 0.65 * intensity)

    def play(self, name: str, volume: float = 0.65, rate: float = 1.0) -> None:
        if not self.enabled or self.muted:
            return
        snd = self.sfx.get(name)
        if snd is None:
            return
        try:
            snd.setVolume(max(0.0, min(1.0, volume)))
            snd.setPlayRate(rate)
            snd.play()
        except Exception:
            pass

    def play_impact(self, now: float, speed: float, is_ball: bool = False, kind: str = "metal") -> None:
        """Play material-appropriate collision sound: metal clang, acrylic clack, wood thud, or ball hit."""
        if not self.enabled or self.muted:
            return
        if is_ball:
            if now - self._last_ball_t < 0.06 or speed < 0.25:
                return
            self._last_ball_t = now
            vol = min(0.75, 0.18 + speed * 0.22)
            self.play("ball_hit", volume=vol, rate=0.92 + min(0.25, speed * 0.06))
            return

        if kind == "wood":
            if now - self._last_wall_t < 0.10 or speed < 0.40:
                return
            self._last_wall_t = now
            vol = min(0.85, 0.20 + speed * 0.26)
            self.play("thud_wood", volume=vol, rate=0.92 + min(0.20, speed * 0.05))
            return

        if now - self._last_impact_t < 0.09 or speed < 0.35:
            return
        self._last_impact_t = now
        vol = min(0.92, 0.22 + speed * 0.28)
        if kind == "acrylic":
            self.play("clack_acrylic", volume=vol, rate=0.95 + min(0.18, speed * 0.04))
        elif speed > 1.15:
            self.play("clang_metal", volume=vol, rate=0.94 + min(0.22, speed * 0.05))
        else:
            self.play("impact_soft", volume=vol * 0.85, rate=0.98)
