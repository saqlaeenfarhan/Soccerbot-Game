"""Keyboard and Panda3D native gamepad input handler with Xbox & PlayStation support.

Gamepad driving modes (bot-relative RC steering, sticks only):
  - "dual_rc"     : Type 1 — Left Stick Y = throttle, Right Stick X = steer (FlySky RC)
  - "right_stick" : Type 2 — Right Stick Y = throttle, Right Stick X = steer
  - "tank"        : Type 3 — Left Stick Y = left tracks, Right Stick Y = right tracks

Button mappings (Xbox -> PlayStation equivalent):
  - face_a (A / Cross)      : Skip (replay/warm-up/pit stop) & Menu Confirm
  - face_b (B / Circle)     : Back / Close Pause
  - face_x (X / Square)     : Restart / Free Reset
  - face_y (Y / Triangle)   : Repair Timeout
  - rshoulder (RB / R1)     : Cycle Camera & Garage Preview Angle
  - lshoulder (LB / L1)     : Toggle Mute Audio
  - start (Start / Options) : Pause / Main Menu
  - dpad + Left Stick       : Full UI & Slider navigation with hold-to-repeat
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from direct.showbase.DirectObject import DirectObject
from panda3d.core import InputDevice

PROMPT_GLYPHS: Dict[str, Dict[str, str]] = {
    "xbox": {
        "confirm": "A",
        "back": "B",
        "reset": "X",
        "repair": "Y",
        "camera": "RB",
        "mute": "LB",
        "pause": "Start",
        "nav": "D-Pad/LS",
        "label": "Xbox",
    },
    "playstation": {
        "confirm": "Cross",
        "back": "Circle",
        "reset": "Square",
        "repair": "Triangle",
        "camera": "R1",
        "mute": "L1",
        "pause": "Options",
        "nav": "D-Pad/LS",
        "label": "PlayStation",
    },
}

_PS_KEYWORDS = (
    "sony",
    "dualshock",
    "dualsense",
    "playstation",
    "wireless controller",
    "ps4",
    "ps5",
    "054c",
)


def detect_controller_family(device_name: str) -> str:
    """Return 'playstation' or 'xbox' from a controller's reported device name."""
    low = (device_name or "").lower()
    if any(k in low for k in ("xbox", "xinput", "microsoft", "045e")):
        return "xbox"
    if any(k in low for k in _PS_KEYWORDS):
        return "playstation"
    return "xbox"


def mix_rc_to_tracks(throttle: float, steer: float) -> Tuple[float, float]:
    """Mix arcade RC throttle (-1..1) and steer (+1=left CCW, -1=right CW) into (left, right) tracks."""
    left = throttle - steer * 0.92
    right = throttle + steer * 0.92
    peak = max(1.0, abs(left), abs(right))
    return (left / peak, right / peak)


def compute_gamepad_tracks(
    lx: float,
    ly: float,
    rx: float,
    ry: float,
    gamepad_mode: str,
    deadzone: float = 0.14,
) -> Tuple[float, float]:
    """Pure function mapping analog stick axes (-1..1) to (left, right) wheel commands."""
    lx = 0.0 if abs(lx) < deadzone else max(-1.0, min(1.0, lx))
    ly = 0.0 if abs(ly) < deadzone else max(-1.0, min(1.0, ly))
    rx = 0.0 if abs(rx) < deadzone else max(-1.0, min(1.0, rx))
    ry = 0.0 if abs(ry) < deadzone else max(-1.0, min(1.0, ry))

    if gamepad_mode == "tank":
        return (ly, ry)

    if gamepad_mode == "right_stick":
        throttle = ry
        steer = -rx  # Stick right (+X) -> turn right (CW, negative steer)
    else:
        # "dual_rc" (FlySky dual-stick RC): Left Stick Y = throttle, Right Stick X = steer
        throttle = ly
        steer = -rx

    if abs(throttle) < deadzone and abs(steer) < deadzone:
        return (0.0, 0.0)
    return mix_rc_to_tracks(throttle, steer)


@dataclass
class PadAction:
    """Discrete gamepad event emitted on button press or navigation repeat."""

    pad_idx: int
    action: str  # confirm|back|reset|repair|camera|mute|pause|nav_up|nav_down|nav_left|nav_right


class InputManager:
    """Tracks simultaneous keyboard keys, hot-plugged Xbox/PlayStation gamepads, and UI nav repeats."""

    BUTTON_CANDIDATES: Dict[str, Tuple[str, ...]] = {
        "confirm": ("face_a", "a"),
        "back": ("face_b", "b"),
        "reset": ("face_x", "x"),
        "repair": ("face_y", "y"),
        "camera": ("rshoulder",),
        "mute": ("lshoulder",),
        "pause": ("start", "menu", "options"),
        "dpad_up": ("dpad_up",),
        "dpad_down": ("dpad_down",),
        "dpad_left": ("dpad_left",),
        "dpad_right": ("dpad_right",),
    }

    NAV_INITIAL_DELAY = 0.34
    NAV_REPEAT_INTERVAL = 0.08

    def __init__(self, base) -> None:
        self.base = base
        self.pressed: Set[str] = set()
        self.gamepads: List[InputDevice] = []
        self.prompt_override: str = "auto"  # "auto" | "xbox" | "playstation"
        self.active_input_source: str = "keyboard"  # "keyboard" | "gamepad" (last device used)

        # Edge-detection & hold-to-repeat state per pad index
        self._prev_buttons: Dict[int, Dict[str, bool]] = {}
        self._nav_hold_timers: Dict[Tuple[int, str], float] = {}
        self._nav_repeating: Dict[Tuple[int, str], bool] = {}

        self._bind_keys()
        self._bind_hotplug()
        self.refresh_gamepads()

    def _bind_keys(self) -> None:
        tracked = [
            "w", "a", "s", "d", "q", "e",
            "arrow_up", "arrow_down", "arrow_left", "arrow_right",
            "u", "j", "o", "l",
        ]
        for k in tracked:
            self.base.accept(k, self._on_key, [k, True])
            self.base.accept(f"{k}-up", self._on_key, [k, False])
        # Also detect mouse clicks / general UI keyboard activity as keyboard-mouse usage
        self.base.accept("mouse1", self.mark_keyboard_used)
        # Clear held keys if the OS window loses focus (use a separate DirectObject so we
        # NEVER overwrite ShowBase's own "window-event" close/resize handler!)
        self._win_listener = DirectObject()
        self._win_listener.accept("window-event", self._on_window_event)

    def _on_window_event(self, win) -> None:
        try:
            if win is not None and not win.getProperties().getForeground():
                self.pressed.clear()
                self.reset_nav_repeat()
        except Exception:
            pass

    def mark_keyboard_used(self) -> None:
        self.active_input_source = "keyboard"

    def mark_gamepad_used(self) -> None:
        self.active_input_source = "gamepad"

    def is_gamepad_active(self) -> bool:
        return self.active_input_source == "gamepad"

    def _bind_hotplug(self) -> None:
        try:
            self.base.accept("connect-device", self._on_device_connected)
            self.base.accept("disconnect-device", self._on_device_disconnected)
        except Exception:
            pass

    def _on_device_connected(self, device: InputDevice) -> None:
        if device.device_class == InputDevice.DeviceClass.gamepad and device not in self.gamepads:
            try:
                self.base.attachInputDevice(device, prefix=f"pad{len(self.gamepads)}")
            except Exception:
                pass
            self.gamepads.append(device)

    def _on_device_disconnected(self, device: InputDevice) -> None:
        if device in self.gamepads:
            try:
                self.base.detachInputDevice(device)
            except Exception:
                pass
            self.gamepads.remove(device)
            self._prev_buttons.clear()
            self._nav_hold_timers.clear()
            self._nav_repeating.clear()
            if not self.gamepads:
                self.active_input_source = "keyboard"

    def _on_key(self, key: str, is_down: bool) -> None:
        if is_down:
            self.pressed.add(key)
            self.active_input_source = "keyboard"
        else:
            self.pressed.discard(key)

    def refresh_gamepads(self) -> None:
        try:
            devices = self.base.devices.getDevices(InputDevice.DeviceClass.gamepad)
            for dev in devices:
                if dev not in self.gamepads:
                    try:
                        self.base.attachInputDevice(dev, prefix=f"pad{len(self.gamepads)}")
                    except Exception:
                        pass
                    self.gamepads.append(dev)
        except Exception:
            pass

    def has_gamepad(self) -> bool:
        return len(self.gamepads) > 0

    def active_prompt_family(self) -> str:
        """Return 'xbox' or 'playstation' based on manual override or connected device."""
        if self.prompt_override in ("xbox", "playstation"):
            return self.prompt_override
        if self.gamepads:
            return detect_controller_family(getattr(self.gamepads[0], "name", ""))
        return "xbox"

    def prompt_glyphs(self) -> Dict[str, str]:
        return PROMPT_GLYPHS[self.active_prompt_family()]

    def _read_axis(self, dev: InputDevice, ax) -> float:
        st = dev.findAxis(ax)
        if not st:
            return 0.0
        return float(st.value)

    def _is_btn_down(self, dev: InputDevice, names: Tuple[str, ...]) -> bool:
        for nm in names:
            st = dev.findButton(nm)
            if st and st.pressed:
                return True
        return False

    def poll_actions(self, dt: float) -> List[PadAction]:
        """Poll all connected gamepads for rising-edge button actions and D-Pad/Left-Stick nav repeats."""
        events: List[PadAction] = []
        for idx, dev in enumerate(self.gamepads):
            if hasattr(dev, "connected") and not dev.connected:
                continue
            prev = self._prev_buttons.setdefault(idx, {})

            # 1. Discrete face/shoulder/start buttons (rising edge only)
            for action in ("confirm", "back", "reset", "repair", "camera", "mute", "pause"):
                down = self._is_btn_down(dev, self.BUTTON_CANDIDATES[action])
                if down:
                    self.active_input_source = "gamepad"
                if down and not prev.get(action, False):
                    events.append(PadAction(pad_idx=idx, action=action))
                prev[action] = down

            # 2. Directional navigation: D-Pad + Left Stick (dominant axis avoids diagonal slider bleed)
            lx = self._read_axis(dev, InputDevice.Axis.left_x)
            ly = self._read_axis(dev, InputDevice.Axis.left_y)
            rx = self._read_axis(dev, InputDevice.Axis.right_x)
            ry = self._read_axis(dev, InputDevice.Axis.right_y)
            if max(abs(lx), abs(ly), abs(rx), abs(ry)) > 0.16:
                self.active_input_source = "gamepad"
            ls_vert = abs(ly) >= abs(lx)
            nav_states = {
                "nav_up": self._is_btn_down(dev, self.BUTTON_CANDIDATES["dpad_up"]) or (ls_vert and ly > 0.58),
                "nav_down": self._is_btn_down(dev, self.BUTTON_CANDIDATES["dpad_down"]) or (ls_vert and ly < -0.58),
                "nav_left": self._is_btn_down(dev, self.BUTTON_CANDIDATES["dpad_left"]) or (not ls_vert and lx < -0.58),
                "nav_right": self._is_btn_down(dev, self.BUTTON_CANDIDATES["dpad_right"]) or (not ls_vert and lx > 0.58),
            }
            for nav_act, is_down in nav_states.items():
                if is_down:
                    self.active_input_source = "gamepad"
                key = (idx, nav_act)
                was_down = prev.get(nav_act, False)
                if is_down and not was_down:
                    events.append(PadAction(pad_idx=idx, action=nav_act))
                    self._nav_hold_timers[key] = 0.0
                    self._nav_repeating[key] = False
                elif is_down and was_down:
                    self._nav_hold_timers[key] = self._nav_hold_timers.get(key, 0.0) + dt
                    threshold = (
                        self.NAV_REPEAT_INTERVAL
                        if self._nav_repeating.get(key, False)
                        else self.NAV_INITIAL_DELAY
                    )
                    if self._nav_hold_timers[key] >= threshold:
                        self._nav_hold_timers[key] = 0.0
                        self._nav_repeating[key] = True
                        events.append(PadAction(pad_idx=idx, action=nav_act))
                else:
                    self._nav_hold_timers[key] = 0.0
                    self._nav_repeating[key] = False
                prev[nav_act] = is_down

        return events

    def reset_nav_repeat(self) -> None:
        """Clear held directional nav repeat timers (prevents driving stick bleed into overlays)."""
        self._nav_hold_timers.clear()
        self._nav_repeating.clear()

    def _read_gamepad_tracks(self, pad_idx: int, gamepad_mode: str) -> Tuple[float, float]:
        if pad_idx >= len(self.gamepads):
            return (0.0, 0.0)
        dev = self.gamepads[pad_idx]
        if hasattr(dev, "connected") and not dev.connected:
            return (0.0, 0.0)
        lx = self._read_axis(dev, InputDevice.Axis.left_x)
        ly = self._read_axis(dev, InputDevice.Axis.left_y)
        rx = self._read_axis(dev, InputDevice.Axis.right_x)
        ry = self._read_axis(dev, InputDevice.Axis.right_y)
        return compute_gamepad_tracks(lx, ly, rx, ry, gamepad_mode)

    def get_player_tracks(
        self,
        player_idx: int,
        control_mode: str,
        gamepad_mode: str = "dual_rc",
    ) -> Tuple[float, float]:
        """Return (left_cmd, right_cmd) in [-1, 1] for player 0 (P1) or player 1 (P2)."""
        gl, gr = self._read_gamepad_tracks(player_idx, gamepad_mode)
        if abs(gl) > 0.05 or abs(gr) > 0.05:
            self.active_input_source = "gamepad"
            return (gl, gr)

        p = self.pressed
        if player_idx == 0:
            if control_mode == "tank":
                left = (1.0 if "q" in p else 0.0) - (1.0 if "a" in p else 0.0)
                right = (1.0 if "e" in p else 0.0) - (1.0 if "d" in p else 0.0)
                return (left, right)
            throttle = (1.0 if "w" in p else 0.0) - (1.0 if "s" in p else 0.0)
            steer = (1.0 if "a" in p else 0.0) - (1.0 if "d" in p else 0.0)
            return mix_rc_to_tracks(throttle, steer)

        # Player 2 keyboard
        if control_mode == "tank":
            left = (1.0 if "u" in p else 0.0) - (1.0 if "j" in p else 0.0)
            right = (1.0 if "o" in p else 0.0) - (1.0 if "l" in p else 0.0)
            return (left, right)
        throttle = (1.0 if "arrow_up" in p else 0.0) - (1.0 if "arrow_down" in p else 0.0)
        steer = (1.0 if "arrow_left" in p else 0.0) - (1.0 if "arrow_right" in p else 0.0)
        return mix_rc_to_tracks(throttle, steer)
