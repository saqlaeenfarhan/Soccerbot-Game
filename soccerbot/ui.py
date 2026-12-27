"""DirectGUI overlays: Main Menu, Interactive 3D Bot Garage, Dimensions, Pause Menu & Telemetry HUD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from direct.gui.DirectGui import (
    DGG,
    DirectButton,
    DirectEntry,
    DirectFrame,
    DirectLabel,
    DirectSlider,
    DirectWaitBar,
)
from panda3d.core import TextNode

from .ai import AI_DIFFICULTIES, AI_PLAYSTYLES
from .bot_config import (
    BRACKET_LABELS,
    BRACKET_SHAPES,
    CHASSIS_MATERIALS,
    COLOR_PALETTE,
    GAMEPAD_MODE_LABELS,
    GAMEPAD_MODES,
    MATERIAL_LABELS,
    BotConfig,
    load_all_presets,
    save_bot_preset,
)
from .constants import DEADLOCK_LIMIT_SEC, MAX_REPAIR_TIMEOUT_SEC, TEAM_A, TEAM_B
from .controls import PROMPT_GLYPHS
from .physics import RoboSoccerPhysics
from .referee import MatchReferee

COL_BG = (0.06, 0.08, 0.12, 0.93)
COL_PANEL = (0.09, 0.12, 0.18, 0.96)
COL_SUBCARD = (0.04, 0.06, 0.09, 0.88)
COL_DIVIDER = (0.24, 0.30, 0.40, 0.72)
COL_BTN = (0.18, 0.26, 0.38, 0.96)
COL_BTN_ACTIVE = (0.22, 0.46, 0.76, 0.98)
COL_BTN_ACCENT = (0.12, 0.56, 0.34, 0.98)
COL_BTN_WARN = (0.72, 0.22, 0.18, 0.96)
COL_FOCUS = (0.86, 0.58, 0.12, 1.0)
COL_TEXT = (0.95, 0.97, 1.0, 1.0)
COL_MUTED = (0.72, 0.78, 0.86, 1.0)
COL_GOLD = (0.98, 0.82, 0.24, 1.0)
COL_TEAM_A = (0.26, 0.58, 1.0, 1.0)
COL_TEAM_B = (0.24, 0.84, 0.46, 1.0)


@dataclass
class NavItem:
    """One focusable button or slider controllable by D-Pad / Left Stick + A/Cross."""

    widget: object
    kind: str  # "button" | "slider"
    normal_color: tuple
    on_confirm: Optional[Callable] = None
    on_left: Optional[Callable] = None
    on_right: Optional[Callable] = None
    label_widget: Optional[object] = None


class MenuNavigator:
    """Manages D-Pad / Left-Stick focus, visual highlight, and slider stepping across any active UI."""

    def __init__(self) -> None:
        self.items: List[NavItem] = []
        self.index: int = 0

    def clear(self) -> None:
        self.items = []
        self.index = 0

    def set_items(self, items: List[NavItem], default_index: int = 0) -> None:
        self.items = items
        self.index = max(0, min(len(items) - 1, default_index)) if items else 0
        self._apply_highlight()

    def move(self, delta: int) -> None:
        if not self.items:
            return
        self._restore(self.index)
        self.index = (self.index + delta) % len(self.items)
        self._apply_highlight()

    def handle_action(self, action: str) -> bool:
        if not self.items:
            return False
        if action == "nav_up":
            self.move(-1)
            return True
        if action == "nav_down":
            self.move(1)
            return True
        item = self.items[self.index]
        if action == "nav_left":
            if item.on_left is not None:
                item.on_left()
                return True
            return False
        if action == "nav_right":
            if item.on_right is not None:
                item.on_right()
                return True
            return False
        if action == "confirm":
            if item.on_confirm is not None:
                item.on_confirm()
                return True
        return False

    def _restore(self, idx: int) -> None:
        if not (0 <= idx < len(self.items)):
            return
        it = self.items[idx]
        try:
            if it.kind == "button":
                it.widget["frameColor"] = it.normal_color
            else:
                it.widget["frameColor"] = (0.22, 0.27, 0.36, 1.0)
                it.widget["thumb_frameColor"] = it.normal_color
                if it.label_widget is not None:
                    it.label_widget["text_fg"] = COL_MUTED
        except Exception:
            pass

    def _apply_highlight(self) -> None:
        for i in range(len(self.items)):
            self._restore(i)
        if not (0 <= self.index < len(self.items)):
            return
        it = self.items[self.index]
        try:
            if it.kind == "button":
                it.widget["frameColor"] = COL_FOCUS
            else:
                it.widget["frameColor"] = (0.42, 0.36, 0.16, 1.0)
                it.widget["thumb_frameColor"] = COL_GOLD
                if it.label_widget is not None:
                    it.label_widget["text_fg"] = COL_GOLD
        except Exception:
            pass


def _btn(parent, text, pos, command, scale=0.052, width=10.5, color=COL_BTN, extra_args=None):
    return DirectButton(
        parent=parent,
        text=text,
        text_fg=COL_TEXT,
        text_scale=1.0,
        text_pos=(0, -0.25),
        frameColor=color,
        frameSize=(-width * 0.5, width * 0.5, -0.72, 0.72),
        relief=DGG.FLAT,
        scale=scale,
        pos=pos,
        command=command,
        extraArgs=extra_args or [],
    )


def _lbl(parent, text, pos, scale=0.048, fg=COL_TEXT, align=TextNode.ACenter):
    return DirectLabel(
        parent=parent,
        text=text,
        text_fg=fg,
        text_align=align,
        frameColor=(0, 0, 0, 0),
        scale=scale,
        pos=pos,
    )


def _bar(parent, x0: float, x1: float, z: float, thickness: float = 0.004, color=COL_DIVIDER):
    return DirectFrame(
        parent=parent,
        frameColor=color,
        frameSize=(x0, x1, -thickness * 0.5, thickness * 0.5),
        pos=(0, 0, z),
    )


def _subcard(parent, x0: float, x1: float, z0: float, z1: float, pos=(0, 0, 0), color=COL_SUBCARD):
    return DirectFrame(
        parent=parent,
        frameColor=color,
        frameSize=(x0, x1, z0, z1),
        pos=pos,
    )


def _fmt_penalty(pts: int, unit: str = "pts") -> str:
    n = abs(int(pts))
    if n == 0:
        return f"0 {unit}" if unit else "0"
    u = "pt" if (n == 1 and unit == "pts") else unit
    return f"-{n} {u}" if u else f"-{n}"


class GameUI:
    """All 2D menus, interactive Bot Garage, Dimensions window, Pause overlay, and live HUD."""

    def __init__(self, base, callbacks: Dict[str, Callable]) -> None:
        self.base = base
        self.cb = callbacks
        self.nav = MenuNavigator()

        self.menu_root: Optional[DirectFrame] = None
        self.garage_root: Optional[DirectFrame] = None
        self.dims_root: Optional[DirectFrame] = None
        self.hud_root: Optional[DirectFrame] = None
        self.pause_root: Optional[DirectFrame] = None
        self.halftime_root: Optional[DirectFrame] = None
        self.repair_root: Optional[DirectFrame] = None
        self.summary_root: Optional[DirectFrame] = None

        # Match setup state
        self.game_mode: str = "vs_ai"            # "vs_ai" | "local_2p" | "freeplay"
        self.ai_difficulty: str = "Competitor"
        self.ai_playstyle: str = "U-Cradle Striker"
        self.enable_warmup: bool = False
        self.enable_replay: bool = True
        self.half_duration_sec: float = 150.0    # 60s (Short) | 150s (Standard) | 300s (Long)
        self.enable_fouls: bool = True           # True (Official) | False (Arcade)
        self.prompt_mode: str = "auto"           # "auto" | "xbox" | "playstation"

        # Garage editing state
        self.garage_team: int = TEAM_A
        self.garage_return_to: str = "menu"      # "menu" | "halftime"
        self.garage_cfg: BotConfig = BotConfig()
        self.presets: List[BotConfig] = load_all_presets()
        self.preset_idx: int = 0
        self._garage_widgets: Dict[str, object] = {}
        self._dims_widgets: Dict[str, object] = {}
        self._pause_widgets: Dict[str, object] = {}
        self._suppress_slider_cb: bool = False
        self._preview_view_lbl: Optional[DirectLabel] = None

        # HUD widget refs
        self._hud: Dict[str, object] = {}
        self._halftime_widgets: Dict[str, object] = {}
        self._repair_widgets: Dict[str, object] = {}
        self._summary_widgets: Dict[str, object] = {}
        self._preview_view_btns: Dict[str, DirectButton] = {}

    def _glyphs(self) -> Dict[str, str]:
        if "get_prompt_glyphs" in self.cb:
            return self.cb["get_prompt_glyphs"]()
        return PROMPT_GLYPHS["xbox"]

    def _is_pad_active(self) -> bool:
        if "is_gamepad_active" in self.cb:
            return bool(self.cb["is_gamepad_active"]())
        return False

    def refresh_prompt_hints(self) -> None:
        """Update menu/garage/pause control footers immediately when active input device switches."""
        g = self._glyphs()
        pad = self._is_pad_active()

        if self.menu_root is not None and hasattr(self, "_menu_footer") and self._menu_footer is not None:
            if pad:
                self._menu_footer["text"] = (
                    f"[{g['nav']}] Navigate  |  [{g['confirm']}] Select  |  [{g['pause']}] Quick Start\n"
                    f"In Match: [{g['reset']}] Reset  |  [{g['repair']}] Repair  |  [{g['camera']}] Cam  |  [{g['mute']}] Mute"
                )
            else:
                self._menu_footer["text"] = (
                    "P1: WASD (RC) or Q/A+E/D (Tank)  |  P2: Arrows or U/J+O/L\n"
                    "[C] Camera  |  [R] P1 Reset  |  [T] P1 Repair  |  [M] Mute  |  [Esc] Pause"
                )

        if self.pause_root is not None and "footer" in self._pause_widgets:
            if pad:
                self._pause_widgets["footer"]["text"] = (
                    f"[{g['nav']}] Move  |  [{g['confirm']}] Select  |  [{g['back']} / {g['pause']}] Resume"
                )
            else:
                self._pause_widgets["footer"]["text"] = "Click an option or press [Esc] to Resume"

        if (self.garage_root is not None or self.dims_root is not None) and self._preview_view_lbl is not None:
            cur_mode = getattr(self, "_preview_view_caption", "3/4 SPIN")
            if pad:
                self._preview_view_lbl["text"] = f"PREVIEW VIEW: {cur_mode}  ([{g['camera']}] View | [{g['back']}] Back)"
            else:
                self._preview_view_lbl["text"] = f"PREVIEW VIEW: {cur_mode}  (Auto-focuses on slider change)"

        if self.halftime_root is not None and "footer" in self._halftime_widgets:
            if pad:
                self._halftime_widgets["footer"]["text"] = f"[{g['nav']}] Select Option  |  [{g['confirm']}] Confirm"
            else:
                self._halftime_widgets["footer"]["text"] = "Click an option or press [Space] to Start 2nd Half"

        if self.repair_root is not None and "footer" in self._repair_widgets:
            if pad:
                self._repair_widgets["footer"]["text"] = f"[{g['confirm']} / {g['back']}] Resume Match Now"
            else:
                self._repair_widgets["footer"]["text"] = "Click button or press [Space / Esc] to Resume Match"

        if self.summary_root is not None and "footer" in self._summary_widgets:
            if pad:
                self._summary_widgets["footer"]["text"] = (
                    f"[{g['nav']}] Choose  |  [{g['confirm']}] Confirm  |  [{g['back']} / {g['pause']}] Main Menu"
                )
            else:
                self._summary_widgets["footer"]["text"] = "Click an option or press [Esc] for Main Menu"

    def is_text_entry_focused(self) -> bool:
        """Return True when the Garage Bot Name DirectEntry currently holds keyboard focus."""
        if self.garage_root is None:
            return False
        ne = self._garage_widgets.get("name_entry")
        if ne is None:
            return False
        try:
            return bool(ne["focus"])
        except Exception:
            return False

    def unfocus_text_entry(self) -> None:
        if self.garage_root is None:
            return
        ne = self._garage_widgets.get("name_entry")
        if ne is not None:
            try:
                ne["focus"] = 0
            except Exception:
                pass

    def hide_all(self) -> None:
        self.nav.clear()
        self._garage_widgets.clear()
        self._dims_widgets.clear()
        self._pause_widgets.clear()
        self._hud.clear()
        self._halftime_widgets.clear()
        self._repair_widgets.clear()
        self._summary_widgets.clear()
        self._preview_view_btns.clear()
        self._preview_view_lbl = None
        for attr in (
            "menu_root",
            "garage_root",
            "dims_root",
            "hud_root",
            "pause_root",
            "halftime_root",
            "repair_root",
            "summary_root",
        ):
            frame = getattr(self, attr)
            if frame is not None:
                frame.destroy()
                setattr(self, attr, None)

    # ------------------------------------------------------------------
    # MAIN MENU
    # ------------------------------------------------------------------
    def show_main_menu(self, cfg_a: BotConfig, cfg_b: BotConfig) -> None:
        self.hide_all()
        root = DirectFrame(parent=self.base.aspect2d, frameColor=(0, 0, 0, 0))
        self.menu_root = root
        g = self._glyphs()

        panel = DirectFrame(
            parent=root,
            frameColor=COL_BG,
            frameSize=(-0.82, 0.82, -0.92, 0.92),
            pos=(-0.48, 0, 0.0),
        )
        _bar(panel, -0.82, 0.82, 0.914, thickness=0.012, color=COL_GOLD)
        _lbl(panel, "ROBO SOCCER 3D", (0, 0, 0.82), scale=0.072, fg=COL_GOLD)
        _lbl(panel, "COMPETITION BOT SIMULATOR", (0, 0, 0.745), scale=0.034, fg=COL_MUTED)
        _bar(panel, -0.70, 0.70, 0.705, thickness=0.003, color=COL_DIVIDER)

        mode_labels = {"vs_ai": "1P vs AI", "local_2p": "Local 2P (Same PC)", "freeplay": "Practice / Freeplay"}
        _lbl(panel, "MATCH MODE", (-0.70, 0, 0.645), scale=0.030, fg=COL_MUTED, align=TextNode.ALeft)
        self._mode_btn = _btn(panel, f"<  {mode_labels[self.game_mode]}  >", (0.0, 0, 0.565), self._cycle_mode, scale=0.040, width=35.0)

        _lbl(panel, "AI & RULES", (-0.70, 0, 0.475), scale=0.030, fg=COL_MUTED, align=TextNode.ALeft)
        # All 2-column rows aligned cleanly to [-0.70, +0.70] with a 0.04 center gutter
        self._diff_btn = _btn(panel, f"Tier: {self.ai_difficulty}", (-0.39, 0, 0.395), self._cycle_diff, scale=0.034, width=18.2)
        self._style_btn = _btn(panel, f"Style: {self.ai_playstyle}", (0.33, 0, 0.395), self._cycle_style, scale=0.034, width=21.8)

        half_lbl = {60.0: "1:00 (Short)", 150.0: "2:30 (Std)", 300.0: "5:00 (Long)"}.get(self.half_duration_sec, "2:30 (Std)")
        self._half_btn = _btn(panel, f"Half: {half_lbl}", (-0.36, 0, 0.290), self._cycle_half_length, scale=0.034, width=20.0)
        self._fouls_btn = _btn(
            panel,
            f"Fouls & DQ: {'Official' if self.enable_fouls else 'Arcade OFF'}",
            (0.36, 0, 0.290),
            self._toggle_fouls,
            scale=0.034,
            width=20.0,
        )

        self._warmup_btn = _btn(panel, f"3-Min Warm-Up: {'ON' if self.enable_warmup else 'OFF'}", (-0.36, 0, 0.185), self._toggle_warmup, scale=0.034, width=20.0)
        self._replay_btn = _btn(panel, f"Slow-Mo Replay: {'ON' if self.enable_replay else 'OFF'}", (0.36, 0, 0.185), self._toggle_replay, scale=0.034, width=20.0)

        p_lbl = {"auto": f"Auto ({g['label']})", "xbox": "Xbox", "playstation": "PlayStation"}[self.prompt_mode]
        self._prompt_btn = _btn(
            panel,
            f"Controller Prompts: {p_lbl}",
            (0.0, 0, 0.080),
            self._cycle_prompt_mode,
            scale=0.034,
            width=41.2,
        )

        _bar(panel, -0.70, 0.70, 0.005, thickness=0.003, color=COL_DIVIDER)
        _lbl(panel, "COMPETING BOTS  (25x25x20cm  |  <=3kg  |  12-24V)", (0, 0, -0.055), scale=0.029, fg=COL_GOLD)
        col_a = (0.14, 0.28, 0.56, 0.95)
        col_b = (0.12, 0.42, 0.24, 0.95)
        btn_ga = _btn(
            panel,
            f"TEAM A: {cfg_a.name} ({cfg_a.material.title()}, {cfg_a.voltage_v:.0f}V)",
            (0.0, 0, -0.145),
            self.cb["open_garage"],
            extra_args=[TEAM_A, "menu"],
            scale=0.035,
            width=40.0,
            color=col_a,
        )
        btn_gb = _btn(
            panel,
            f"TEAM B: {cfg_b.name} ({cfg_b.material.title()}, {cfg_b.voltage_v:.0f}V)",
            (0.0, 0, -0.250),
            self.cb["open_garage"],
            extra_args=[TEAM_B, "menu"],
            scale=0.035,
            width=40.0,
            color=col_b,
        )

        _bar(panel, -0.70, 0.70, -0.335, thickness=0.003, color=COL_DIVIDER)
        btn_start = _btn(panel, "START MATCH", (0.0, 0, -0.445), self.cb["start_match"], scale=0.056, width=22.0, color=COL_BTN_ACCENT)
        btn_quit = _btn(panel, "QUIT", (0.0, 0, -0.590), self.cb["quit"], scale=0.040, width=15.0, color=COL_BTN_WARN)

        _subcard(panel, -0.76, 0.76, -0.875, -0.705)
        self._menu_footer = _lbl(panel, "", (0.0, 0, -0.770), scale=0.029, fg=COL_MUTED)
        self.refresh_prompt_hints()

        self.nav.set_items(
            [
                NavItem(self._mode_btn, "button", COL_BTN, self._cycle_mode, lambda: self._cycle_mode(-1), lambda: self._cycle_mode(1)),
                NavItem(self._diff_btn, "button", COL_BTN, self._cycle_diff, lambda: self._cycle_diff(-1), lambda: self._cycle_diff(1)),
                NavItem(self._style_btn, "button", COL_BTN, self._cycle_style, lambda: self._cycle_style(-1), lambda: self._cycle_style(1)),
                NavItem(self._half_btn, "button", COL_BTN, self._cycle_half_length, lambda: self._cycle_half_length(-1), lambda: self._cycle_half_length(1)),
                NavItem(self._fouls_btn, "button", COL_BTN, self._toggle_fouls, self._toggle_fouls, self._toggle_fouls),
                NavItem(self._warmup_btn, "button", COL_BTN, self._toggle_warmup, self._toggle_warmup, self._toggle_warmup),
                NavItem(self._replay_btn, "button", COL_BTN, self._toggle_replay, self._toggle_replay, self._toggle_replay),
                NavItem(self._prompt_btn, "button", COL_BTN, self._cycle_prompt_mode, lambda: self._cycle_prompt_mode(-1), lambda: self._cycle_prompt_mode(1)),
                NavItem(btn_ga, "button", col_a, lambda: self.cb["open_garage"](TEAM_A, "menu")),
                NavItem(btn_gb, "button", col_b, lambda: self.cb["open_garage"](TEAM_B, "menu")),
                NavItem(btn_start, "button", COL_BTN_ACCENT, self.cb["start_match"]),
                NavItem(btn_quit, "button", COL_BTN_WARN, self.cb["quit"]),
            ],
            default_index=10,  # Focus START MATCH by default!
        )

    def _cycle_mode(self, step: int = 1) -> None:
        order = ["vs_ai", "local_2p", "freeplay"]
        self.game_mode = order[(order.index(self.game_mode) + step) % len(order)]
        labels = {"vs_ai": "1P vs AI", "local_2p": "Local 2P (Same PC)", "freeplay": "Practice / Freeplay"}
        self._mode_btn["text"] = f"<  {labels[self.game_mode]}  >"

    def _cycle_diff(self, step: int = 1) -> None:
        idx = (AI_DIFFICULTIES.index(self.ai_difficulty) + step) % len(AI_DIFFICULTIES)
        self.ai_difficulty = AI_DIFFICULTIES[idx]
        self._diff_btn["text"] = f"Tier: {self.ai_difficulty}"

    def _cycle_style(self, step: int = 1) -> None:
        idx = (AI_PLAYSTYLES.index(self.ai_playstyle) + step) % len(AI_PLAYSTYLES)
        self.ai_playstyle = AI_PLAYSTYLES[idx]
        self._style_btn["text"] = f"Style: {self.ai_playstyle}"

    def _toggle_warmup(self) -> None:
        self.enable_warmup = not self.enable_warmup
        self._warmup_btn["text"] = f"3-Min Warm-Up: {'ON' if self.enable_warmup else 'OFF'}"

    def _cycle_half_length(self, step: int = 1) -> None:
        order = [60.0, 150.0, 300.0]
        cur = order.index(self.half_duration_sec) if self.half_duration_sec in order else 1
        self.half_duration_sec = order[(cur + step) % len(order)]
        labels = {60.0: "1:00 (Short)", 150.0: "2:30 (Std)", 300.0: "5:00 (Long)"}
        self._half_btn["text"] = f"Half: {labels[self.half_duration_sec]}"

    def _toggle_fouls(self) -> None:
        self.enable_fouls = not self.enable_fouls
        self._fouls_btn["text"] = f"Fouls & DQ: {'Official' if self.enable_fouls else 'Arcade OFF'}"

    def _toggle_replay(self) -> None:
        self.enable_replay = not self.enable_replay
        self._replay_btn["text"] = f"Slow-Mo Replay: {'ON' if self.enable_replay else 'OFF'}"

    def _cycle_prompt_mode(self, step: int = 1) -> None:
        order = ["auto", "xbox", "playstation"]
        self.prompt_mode = order[(order.index(self.prompt_mode) + step) % len(order)]
        if "set_prompt_mode" in self.cb:
            self.cb["set_prompt_mode"](self.prompt_mode)
        g = self._glyphs()
        p_lbl = {"auto": f"Auto ({g['label']})", "xbox": "Xbox", "playstation": "PlayStation"}[self.prompt_mode]
        self._prompt_btn["text"] = f"Controller Prompts: {p_lbl}"
        self.refresh_prompt_hints()

    # ------------------------------------------------------------------
    # INTERACTIVE 3D BOT GARAGE
    # ------------------------------------------------------------------
    def show_garage(self, team: int, current_cfg: BotConfig, return_to: str = "menu") -> None:
        self.hide_all()
        self.garage_team = team
        self.garage_return_to = return_to
        self.garage_cfg = BotConfig.from_dict(current_cfg.to_dict())
        self.presets = load_all_presets()
        self.preset_idx = next((i for i, p in enumerate(self.presets) if p.name == self.garage_cfg.name), 0)
        self._garage_widgets.clear()

        root = DirectFrame(parent=self.base.aspect2d, frameColor=(0, 0, 0, 0))
        self.garage_root = root

        panel = DirectFrame(
            parent=root,
            frameColor=COL_BG,
            frameSize=(-0.82, 0.82, -0.95, 0.95),
            pos=(-0.86, 0, 0.0),
        )
        panel.setScale(0.92, 1.0, 1.0)
        t_name = "TEAM A" if team == TEAM_A else "TEAM B"
        t_col = COL_TEAM_A if team == TEAM_A else COL_TEAM_B
        _bar(panel, -0.82, 0.82, 0.944, thickness=0.012, color=t_col)
        _lbl(panel, f"{t_name} — BOT GARAGE & INSPECTION", (0, 0, 0.865), scale=0.050, fg=t_col)
        _bar(panel, -0.74, 0.74, 0.825, thickness=0.003, color=COL_DIVIDER)

        _lbl(panel, "Load JSON Preset:", (-0.74, 0, 0.760), scale=0.031, fg=COL_MUTED, align=TextNode.ALeft)
        preset_btn = _btn(panel, f"< {self.garage_cfg.name} >", (0.24, 0, 0.768), self._cycle_preset, scale=0.033, width=30.0)
        self._garage_widgets["preset_btn"] = preset_btn

        _lbl(panel, "Bot Name:", (-0.74, 0, 0.660), scale=0.031, fg=COL_MUTED, align=TextNode.ALeft)
        name_entry = DirectEntry(
            parent=panel,
            initialText=self.garage_cfg.name,
            scale=0.037,
            pos=(-0.34, 0, 0.652),
            width=18,
            numLines=1,
            frameColor=(0.15, 0.19, 0.27, 1.0),
            text_fg=COL_TEXT,
            focus=0,
        )
        self._garage_widgets["name_entry"] = name_entry
        save_btn = _btn(panel, "SAVE JSON", (0.56, 0, 0.662), self._save_current_preset, scale=0.033, width=10.8, color=COL_BTN_ACCENT)

        # Unified [-0.74, +0.74] grid across all Garage configuration buttons
        bracket_btn = _btn(panel, f"Bracket: {BRACKET_LABELS[self.garage_cfg.bracket_shape]}", (-0.33, 0, 0.560), self._cycle_bracket, scale=0.032, width=25.6)
        color_btn = _btn(panel, f"Paint: {self.garage_cfg.color_name}", (0.43, 0, 0.560), self._cycle_color, scale=0.032, width=19.4)
        mat_btn = _btn(
            panel,
            f"Material: {MATERIAL_LABELS[self.garage_cfg.material]}",
            (0.0, 0, 0.468),
            self._cycle_material,
            scale=0.032,
            width=46.2,
        )
        gp_btn = _btn(
            panel,
            f"Gamepad: {GAMEPAD_MODE_LABELS[self.garage_cfg.gamepad_mode]}",
            (0.0, 0, 0.376),
            self._cycle_gamepad_mode,
            scale=0.032,
            width=46.2,
        )
        ctrl_btn = _btn(
            panel,
            f"Keyboard: {'RC Throttle+Steer' if self.garage_cfg.control_mode == 'rc' else 'Tank-Drive (Dual Track)'}",
            (0.0, 0, 0.284),
            self._toggle_ctrl_mode,
            scale=0.032,
            width=46.2,
        )
        self._garage_widgets["bracket_btn"] = bracket_btn
        self._garage_widgets["color_btn"] = color_btn
        self._garage_widgets["mat_btn"] = mat_btn
        self._garage_widgets["gp_btn"] = gp_btn
        self._garage_widgets["ctrl_btn"] = ctrl_btn

        nav_items: List[NavItem] = [
            NavItem(preset_btn, "button", COL_BTN, self._cycle_preset, lambda: self._cycle_preset(-1), lambda: self._cycle_preset(1)),
            NavItem(save_btn, "button", COL_BTN_ACCENT, self._save_current_preset),
            NavItem(bracket_btn, "button", COL_BTN, self._cycle_bracket, lambda: self._cycle_bracket(-1), lambda: self._cycle_bracket(1)),
            NavItem(color_btn, "button", COL_BTN, self._cycle_color, lambda: self._cycle_color(-1), lambda: self._cycle_color(1)),
            NavItem(mat_btn, "button", COL_BTN, self._cycle_material, lambda: self._cycle_material(-1), lambda: self._cycle_material(1)),
            NavItem(gp_btn, "button", COL_BTN, self._cycle_gamepad_mode, lambda: self._cycle_gamepad_mode(-1), lambda: self._cycle_gamepad_mode(1)),
            NavItem(ctrl_btn, "button", COL_BTN, self._toggle_ctrl_mode, self._toggle_ctrl_mode, self._toggle_ctrl_mode),
        ]

        sliders = [
            ("bracket_height_cm", "Wedge / Bracket Height (2.5-14cm)", 2.5, 14.0, 0.3, 0.17, "{:.1f} cm"),
            ("pocket_depth_cm", "Inward Ball Pocket Depth (0-6cm)", 0.0, 6.0, 0.2, 0.065, "{:.1f} cm"),
            ("weight_kg", "Total Weight (<=3.0kg)", 1.2, 3.0, 0.05, -0.04, "{:.2f} kg"),
            ("voltage_v", "Motor Voltage (12-24V)", 12.0, 24.0, 0.5, -0.145, "{:.1f} V"),
            ("tire_grip", "Tire Rubber Grip", 0.50, 1.00, 0.02, -0.25, "{:.0%}"),
        ]
        self._suppress_slider_cb = True
        for field_name, label, vmin, vmax, step, ypos, fmt in sliders:
            val = getattr(self.garage_cfg, field_name)
            title_lbl = _lbl(panel, label, (-0.74, 0, ypos + 0.030), scale=0.030, fg=COL_MUTED, align=TextNode.ALeft)
            val_lbl = _lbl(panel, fmt.format(val), (0.74, 0, ypos + 0.030), scale=0.032, fg=COL_GOLD, align=TextNode.ARight)
            sl = DirectSlider(
                parent=panel,
                range=(vmin, vmax),
                value=val,
                pageSize=(vmax - vmin) * 0.1,
                scale=0.72,
                pos=(0.0, 0, ypos - 0.016),
                frameSize=(-1.0, 1.0, -0.020, 0.020),
                thumb_frameSize=(-0.026, 0.026, -0.036, 0.036),
                frameColor=(0.22, 0.27, 0.36, 1.0),
                thumb_frameColor=t_col,
                command=self._on_garage_slider,
                extraArgs=[field_name, fmt],
            )
            self._garage_widgets[f"sl_{field_name}"] = sl
            self._garage_widgets[f"vl_{field_name}"] = val_lbl
            nav_items.append(
                NavItem(
                    sl,
                    "slider",
                    t_col,
                    on_left=lambda fn=field_name, st=step, fm=fmt: self._nudge_garage_slider(fn, -st, fm),
                    on_right=lambda fn=field_name, st=step, fm=fmt: self._nudge_garage_slider(fn, st, fm),
                    label_widget=title_lbl,
                )
            )
        self._suppress_slider_cb = False

        dims_col = (0.24, 0.34, 0.56, 0.98)
        dims_btn = _btn(panel, "CUSTOMIZE ALL HEIGHTS & LENGTHS >", (0.0, 0, -0.360), self.show_dimensions_window, scale=0.036, width=41.1, color=dims_col)

        _subcard(panel, -0.74, 0.74, -0.745, -0.435)
        self._garage_widgets["compliance_lbl"] = _lbl(panel, "", (0.0, 0, -0.485), scale=0.031, fg=(0.3, 0.98, 0.5, 1.0))
        self._garage_widgets["specs_lbl"] = _lbl(panel, "", (0.0, 0, -0.595), scale=0.030, fg=COL_TEXT)
        self._garage_widgets["save_status"] = _lbl(panel, "", (0.0, 0, -0.710), scale=0.029, fg=COL_GOLD)

        apply_btn = _btn(panel, "APPLY & RETURN", (0.0, 0, -0.845), self._apply_garage, scale=0.048, width=22.0, color=COL_BTN_ACCENT)
        nav_items.append(NavItem(dims_btn, "button", dims_col, self.show_dimensions_window))
        nav_items.append(NavItem(apply_btn, "button", COL_BTN_ACCENT, self._apply_garage))

        self.nav.set_items(nav_items, default_index=0)
        self._attach_preview_view_bar(root)
        self._refresh_garage_readout()

    def _nudge_garage_slider(self, field_name: str, delta: float, fmt: str) -> None:
        sl = self._garage_widgets.get(f"sl_{field_name}")
        if sl is None:
            return
        rmin, rmax = sl["range"]
        nv = max(rmin, min(rmax, float(getattr(self.garage_cfg, field_name)) + delta))
        self._suppress_slider_cb = True
        sl["value"] = nv
        self._suppress_slider_cb = False
        self._on_garage_slider(field_name, fmt)

    def _attach_preview_view_bar(self, root: DirectFrame) -> None:
        cur_mode = getattr(self.base, "garage_view_mode", "spin")
        mode_labels = {"front": "FRONT", "side": "SIDE", "top": "TOP", "spin": "3/4 SPIN"}
        self._preview_view_caption = mode_labels.get(cur_mode, "3/4 SPIN")
        self._preview_view_btns.clear()
        bar = DirectFrame(
            parent=root,
            frameColor=(0.06, 0.08, 0.12, 0.92),
            frameSize=(-0.64, 0.64, -0.105, 0.105),
            pos=(0.66, 0, -0.82),
        )
        _bar(bar, -0.64, 0.64, 0.100, thickness=0.008, color=COL_GOLD)
        self._preview_view_lbl = _lbl(bar, "", (0, 0, 0.050), scale=0.028, fg=COL_GOLD)
        self.refresh_prompt_hints()
        buttons = [
            ("FRONT", "front", -0.45),
            ("SIDE", "side", -0.15),
            ("TOP", "top", 0.15),
            ("3/4 SPIN", "spin", 0.45),
        ]
        for label, mode, xpos in buttons:
            btn = _btn(
                bar,
                label,
                (xpos, 0, -0.035),
                self._select_preview_view,
                extra_args=[mode, label],
                scale=0.036,
                width=7.4,
                color=COL_BTN_ACTIVE if mode == cur_mode else COL_BTN,
            )
            self._preview_view_btns[mode] = btn

    def _select_preview_view(self, mode: str, label: str) -> None:
        self._preview_view_caption = label
        for m, btn in self._preview_view_btns.items():
            try:
                btn["frameColor"] = COL_BTN_ACTIVE if m == mode else COL_BTN
            except Exception:
                pass
        self.refresh_prompt_hints()
        if "set_garage_view" in self.cb:
            self.cb["set_garage_view"](mode)

    def _auto_focus_for_field(self, field_name: str) -> None:
        mapping = {
            "bracket_height_cm": ("front", "FRONT VIEW (Wedge / Bracket Height)"),
            "bracket_clearance_cm": ("front", "FRONT VIEW (Bracket Ground Clearance)"),
            "bracket_length_cm": ("front", "FRONT VIEW (Bracket Width / Span)"),
            "bracket_gap_cm": ("top", "TOP VIEW (Bracket Ball Gap)"),
            "pocket_depth_cm": ("front", "FRONT VIEW (Inward Ball Pocket)"),
            "chassis_length_cm": ("side", "SIDE VIEW (Chassis Length)"),
            "chassis_height_cm": ("side", "SIDE VIEW (Chassis Height)"),
            "wheel_diameter_cm": ("side", "SIDE VIEW (Wheel Diameter)"),
            "bracket_depth_cm": ("side", "SIDE VIEW (Bracket Forward Depth)"),
            "chassis_width_cm": ("top", "TOP VIEW (Chassis Width)"),
            "bracket_angle_deg": ("top", "TOP VIEW (Bracket Angle Theta)"),
        }
        if field_name in mapping:
            mode, caption = mapping[field_name]
            self._select_preview_view(mode, caption)

    def _on_garage_slider(self, field_name: str, fmt: str) -> None:
        if self._suppress_slider_cb:
            return
        sl = self._garage_widgets.get(f"sl_{field_name}")
        vl = self._garage_widgets.get(f"vl_{field_name}")
        if sl is None or vl is None:
            return
        val = float(sl["value"])
        old_val = float(getattr(self.garage_cfg, field_name))
        if abs(val - old_val) < 1e-3:
            return
        setattr(self.garage_cfg, field_name, val)
        self.garage_cfg = self.garage_cfg.clamped()
        clamped_val = float(getattr(self.garage_cfg, field_name))
        vl["text"] = fmt.format(clamped_val)
        if abs(float(sl["value"]) - clamped_val) > 0.02:
            self._suppress_slider_cb = True
            sl["value"] = clamped_val
            self._suppress_slider_cb = False
        self._auto_focus_for_field(field_name)
        rebuild_mesh = field_name in ("bracket_height_cm", "pocket_depth_cm")
        self._refresh_garage_readout(rebuild_mesh=rebuild_mesh)

    def _cycle_preset(self, step: int = 1) -> None:
        if not self.presets:
            return
        self.preset_idx = (self.preset_idx + step) % len(self.presets)
        p = self.presets[self.preset_idx]
        ctrl_keep = self.garage_cfg.control_mode
        gp_keep = self.garage_cfg.gamepad_mode
        self.garage_cfg = BotConfig.from_dict(p.to_dict())
        self.garage_cfg.control_mode = ctrl_keep
        self.garage_cfg.gamepad_mode = gp_keep
        self._sync_garage_controls()
        self._refresh_garage_readout()

    def _cycle_bracket(self, step: int = 1) -> None:
        i = (BRACKET_SHAPES.index(self.garage_cfg.bracket_shape) + step) % len(BRACKET_SHAPES)
        self.garage_cfg.bracket_shape = BRACKET_SHAPES[i]
        self.garage_cfg = self.garage_cfg.clamped()
        self._garage_widgets["bracket_btn"]["text"] = f"Bracket: {BRACKET_LABELS[self.garage_cfg.bracket_shape]}"
        self._refresh_garage_readout()

    def _cycle_color(self, step: int = 1) -> None:
        names = list(COLOR_PALETTE.keys())
        cur = names.index(self.garage_cfg.color_name) if self.garage_cfg.color_name in names else 0
        self.garage_cfg.color_name = names[(cur + step) % len(names)]
        self._garage_widgets["color_btn"]["text"] = f"Paint: {self.garage_cfg.color_name}"
        self._refresh_garage_readout()

    def _cycle_material(self, step: int = 1) -> None:
        cur = CHASSIS_MATERIALS.index(self.garage_cfg.material) if self.garage_cfg.material in CHASSIS_MATERIALS else 0
        self.garage_cfg.material = CHASSIS_MATERIALS[(cur + step) % len(CHASSIS_MATERIALS)]
        self._garage_widgets["mat_btn"]["text"] = f"Material: {MATERIAL_LABELS[self.garage_cfg.material]}"
        self._refresh_garage_readout()

    def _cycle_gamepad_mode(self, step: int = 1) -> None:
        i = (GAMEPAD_MODES.index(self.garage_cfg.gamepad_mode) + step) % len(GAMEPAD_MODES)
        self.garage_cfg.gamepad_mode = GAMEPAD_MODES[i]
        self._garage_widgets["gp_btn"]["text"] = f"Gamepad: {GAMEPAD_MODE_LABELS[self.garage_cfg.gamepad_mode]}"

    def _toggle_ctrl_mode(self) -> None:
        self.garage_cfg.control_mode = "tank" if self.garage_cfg.control_mode == "rc" else "rc"
        lbl = "RC Throttle+Steer" if self.garage_cfg.control_mode == "rc" else "Tank-Drive (Dual Track)"
        self._garage_widgets["ctrl_btn"]["text"] = f"Keyboard: {lbl}"

    def _sync_garage_controls(self) -> None:
        self._suppress_slider_cb = True
        self._garage_widgets["preset_btn"]["text"] = f"< {self.garage_cfg.name} >"
        self._garage_widgets["name_entry"].enterText(self.garage_cfg.name)
        self._garage_widgets["bracket_btn"]["text"] = f"Bracket: {BRACKET_LABELS[self.garage_cfg.bracket_shape]}"
        self._garage_widgets["color_btn"]["text"] = f"Paint: {self.garage_cfg.color_name}"
        self._garage_widgets["mat_btn"]["text"] = f"Material: {MATERIAL_LABELS[self.garage_cfg.material]}"
        self._garage_widgets["gp_btn"]["text"] = f"Gamepad: {GAMEPAD_MODE_LABELS[self.garage_cfg.gamepad_mode]}"
        fmts = {
            "bracket_height_cm": "{:.1f} cm",
            "pocket_depth_cm": "{:.1f} cm",
            "weight_kg": "{:.2f} kg",
            "voltage_v": "{:.1f} V",
            "tire_grip": "{:.0%}",
        }
        for k, fmt in fmts.items():
            if f"sl_{k}" in self._garage_widgets:
                v = getattr(self.garage_cfg, k)
                self._garage_widgets[f"sl_{k}"]["value"] = v
                self._garage_widgets[f"vl_{k}"]["text"] = fmt.format(v)
        self._suppress_slider_cb = False

    def _refresh_garage_readout(self, rebuild_mesh: bool = True) -> None:
        ok, errs = self.garage_cfg.validate()
        perf = self.garage_cfg.derived_performance()
        tot_len = self.garage_cfg.total_length_cm()
        eff_h = self.garage_cfg.effective_height_cm()
        if ok:
            self._garage_widgets["compliance_lbl"]["text"] = (
                f"RULEBOOK COMPLIANT  ({tot_len:.1f}x{self.garage_cfg.chassis_width_cm:.1f}x"
                f"{eff_h:.1f} cm | Theta={self.garage_cfg.bracket_angle_deg:.0f} deg)"
            )
            self._garage_widgets["compliance_lbl"]["text_fg"] = (0.30, 0.98, 0.50, 1.0)
        else:
            self._garage_widgets["compliance_lbl"]["text"] = f"VIOLATION: {errs[0]}"
            self._garage_widgets["compliance_lbl"]["text_fg"] = (1.0, 0.30, 0.25, 1.0)

        batt_mins = (1.0 / (perf["battery_drain_rate"] * 0.65)) / 60.0
        self._garage_widgets["specs_lbl"]["text"] = (
            f"Top Speed: {perf['max_speed']:.2f} m/s   |   Push Force: {perf['drive_force']:.1f} N\n"
            f"Armor Integrity: {perf['max_integrity']:.0f} HP   |   Est. Battery: ~{batt_mins:.1f} min"
        )
        if rebuild_mesh:
            self.cb["preview_garage_bot"](self.garage_cfg)

    def _save_current_preset(self) -> None:
        ne = self._garage_widgets.get("name_entry")
        if ne is not None:
            nm = ne.get().strip()
            if nm:
                self.garage_cfg.name = nm
        fp = save_bot_preset(self.garage_cfg)
        self.presets = load_all_presets()
        self._garage_widgets["save_status"]["text"] = f"Saved preset to presets/{fp.name}"

    def _apply_garage(self) -> None:
        ne = self._garage_widgets.get("name_entry")
        if ne is not None:
            nm = ne.get().strip()
            if nm:
                self.garage_cfg.name = nm
        self.cb["apply_garage"](self.garage_team, self.garage_cfg.clamped(), self.garage_return_to)

    # ------------------------------------------------------------------
    # DETAILED DIMENSIONS & GEOMETRY CUSTOMIZATION WINDOW
    # ------------------------------------------------------------------
    def show_dimensions_window(self) -> None:
        if self.garage_root is not None:
            ne = self._garage_widgets.get("name_entry")
            if ne is not None:
                nm = ne.get().strip()
                if nm:
                    self.garage_cfg.name = nm
            self.garage_root.destroy()
            self.garage_root = None

        if self.dims_root is not None:
            self.dims_root.destroy()
            self.dims_root = None
        self._dims_widgets.clear()

        root = DirectFrame(parent=self.base.aspect2d, frameColor=(0, 0, 0, 0))
        self.dims_root = root
        t_col = COL_TEAM_A if self.garage_team == TEAM_A else COL_TEAM_B

        panel = DirectFrame(
            parent=root,
            frameColor=COL_BG,
            frameSize=(-0.82, 0.82, -0.95, 0.95),
            pos=(-0.86, 0, 0.0),
        )
        panel.setScale(0.92, 1.0, 1.0)
        _bar(panel, -0.82, 0.82, 0.944, thickness=0.012, color=t_col)
        _lbl(panel, "INDIVIDUAL DIMENSIONS & GEOMETRY", (0, 0, 0.865), scale=0.049, fg=t_col)
        _lbl(
            panel,
            f"{self.garage_cfg.name}  ({BRACKET_LABELS[self.garage_cfg.bracket_shape]})  —  Max 25 x 25 x 20 cm",
            (0, 0, 0.798),
            scale=0.031,
            fg=COL_MUTED,
        )
        _bar(panel, -0.74, 0.74, 0.768, thickness=0.003, color=COL_DIVIDER)

        dim_specs = [
            ("chassis_length_cm", "Chassis Length", 12.0, 22.0, 0.3, "{:.1f} cm"),
            ("chassis_width_cm", "Chassis Width", 14.0, 24.5, 0.3, "{:.1f} cm"),
            ("chassis_height_cm", "Chassis Body Height", 6.5, 19.5, 0.3, "{:.1f} cm"),
            ("wheel_diameter_cm", "Wheel Diameter", 4.5, 8.5, 0.2, "{:.1f} cm"),
            ("bracket_length_cm", "Bracket Span / Width (<=20cm)", 6.0, 20.0, 0.3, "{:.1f} cm"),
            ("bracket_depth_cm", "Bracket Forward Depth", 2.0, 9.5, 0.2, "{:.1f} cm"),
            ("bracket_height_cm", "Wedge / Bracket Height", 2.5, 14.0, 0.3, "{:.1f} cm"),
            ("bracket_clearance_cm", "Bracket Ground Clearance", 0.3, 4.0, 0.1, "{:.1f} cm"),
            ("bracket_gap_cm", "Bracket Ball Gap (7.2-16cm)", 7.2, 16.0, 0.2, "{:.1f} cm"),
            ("pocket_depth_cm", "Inward Ball Pocket Depth", 0.0, 6.0, 0.2, "{:.1f} cm"),
            ("bracket_angle_deg", "Bracket Angle Theta (>=90 deg)", 90.0, 150.0, 2.0, "{:.0f} deg"),
        ]

        nav_items: List[NavItem] = []
        self._suppress_slider_cb = True
        y_start = 0.715
        y_step = 0.112
        for idx, (field_name, label, vmin, vmax, step, fmt) in enumerate(dim_specs):
            ypos = y_start - idx * y_step
            val = getattr(self.garage_cfg, field_name)
            title_lbl = _lbl(panel, label, (-0.74, 0, ypos + 0.024), scale=0.028, fg=COL_MUTED, align=TextNode.ALeft)
            val_lbl = _lbl(panel, fmt.format(val), (0.74, 0, ypos + 0.024), scale=0.030, fg=COL_GOLD, align=TextNode.ARight)
            sl = DirectSlider(
                parent=panel,
                range=(vmin, vmax),
                value=val,
                pageSize=(vmax - vmin) * 0.1,
                scale=0.72,
                pos=(0.0, 0, ypos - 0.017),
                frameSize=(-1.0, 1.0, -0.020, 0.020),
                thumb_frameSize=(-0.026, 0.026, -0.036, 0.036),
                frameColor=(0.22, 0.27, 0.36, 1.0),
                thumb_frameColor=t_col,
                command=self._on_dims_slider,
                extraArgs=[field_name, fmt],
            )
            self._dims_widgets[f"sl_{field_name}"] = sl
            self._dims_widgets[f"vl_{field_name}"] = val_lbl
            nav_items.append(
                NavItem(
                    sl,
                    "slider",
                    t_col,
                    on_left=lambda fn=field_name, st=step, fm=fmt: self._nudge_dims_slider(fn, -st, fm),
                    on_right=lambda fn=field_name, st=step, fm=fmt: self._nudge_dims_slider(fn, st, fm),
                    label_widget=title_lbl,
                )
            )
        self._suppress_slider_cb = False

        _subcard(panel, -0.74, 0.74, -0.755, -0.545)
        self._dims_widgets["box_lbl"] = _lbl(panel, "", (0.0, 0, -0.610), scale=0.030, fg=(0.3, 0.98, 0.5, 1.0))
        self._dims_widgets["note_lbl"] = _lbl(panel, "", (0.0, 0, -0.700), scale=0.028, fg=COL_MUTED)

        back_btn = _btn(panel, "< BACK TO GARAGE", (-0.38, 0, -0.848), self.close_dimensions_to_garage, scale=0.041, width=17.5, color=COL_BTN)
        apply_btn = _btn(panel, "APPLY & RETURN", (0.38, 0, -0.848), self._apply_from_dims, scale=0.041, width=17.5, color=COL_BTN_ACCENT)
        nav_items.append(NavItem(back_btn, "button", COL_BTN, self.close_dimensions_to_garage, on_right=lambda: self.nav.move(1)))
        nav_items.append(NavItem(apply_btn, "button", COL_BTN_ACCENT, self._apply_from_dims, on_left=lambda: self.nav.move(-1)))

        self.nav.set_items(nav_items, default_index=6)  # Start focused on Wedge / Bracket Height!
        self._attach_preview_view_bar(root)
        self._refresh_dims_readout()

    def _nudge_dims_slider(self, field_name: str, delta: float, fmt: str) -> None:
        sl = self._dims_widgets.get(f"sl_{field_name}")
        if sl is None:
            return
        rmin, rmax = sl["range"]
        nv = round(max(rmin, min(rmax, float(getattr(self.garage_cfg, field_name)) + delta)), 1)
        self._suppress_slider_cb = True
        sl["value"] = nv
        self._suppress_slider_cb = False
        self._on_dims_slider(field_name, fmt)

    def _on_dims_slider(self, field_name: str, fmt: str) -> None:
        if self._suppress_slider_cb:
            return
        sl = self._dims_widgets.get(f"sl_{field_name}")
        if sl is None:
            return
        new_val = round(float(sl["value"]), 1)
        old_val = round(float(getattr(self.garage_cfg, field_name)), 1)
        if abs(new_val - old_val) < 0.05:
            return

        setattr(self.garage_cfg, field_name, new_val)
        if field_name == "chassis_length_cm" and self.garage_cfg.total_length_cm() > 25.0:
            self.garage_cfg.bracket_depth_cm = max(2.0, round(25.0 - self.garage_cfg.chassis_length_cm, 1))
        elif field_name == "bracket_depth_cm" and self.garage_cfg.total_length_cm() > 25.0:
            self.garage_cfg.chassis_length_cm = max(12.0, round(25.0 - self.garage_cfg.bracket_depth_cm, 1))
        self.garage_cfg = self.garage_cfg.clamped()

        fmts = {
            "chassis_length_cm": "{:.1f} cm",
            "chassis_width_cm": "{:.1f} cm",
            "chassis_height_cm": "{:.1f} cm",
            "wheel_diameter_cm": "{:.1f} cm",
            "bracket_length_cm": "{:.1f} cm",
            "bracket_depth_cm": "{:.1f} cm",
            "bracket_height_cm": "{:.1f} cm",
            "bracket_clearance_cm": "{:.1f} cm",
            "bracket_gap_cm": "{:.1f} cm",
            "pocket_depth_cm": "{:.1f} cm",
            "bracket_angle_deg": "{:.0f} deg",
        }
        self._suppress_slider_cb = True
        for k, fstr in fmts.items():
            v = getattr(self.garage_cfg, k)
            vl = self._dims_widgets.get(f"vl_{k}")
            if vl is not None:
                vl["text"] = fstr.format(v)
            other_sl = self._dims_widgets.get(f"sl_{k}")
            if other_sl is not None and abs(float(other_sl["value"]) - v) > 0.09:
                other_sl["value"] = v
        self._suppress_slider_cb = False
        self._auto_focus_for_field(field_name)
        self._refresh_dims_readout()

    def _refresh_dims_readout(self) -> None:
        ok, errs = self.garage_cfg.validate()
        tot_l = self.garage_cfg.total_length_cm()
        eff_h = self.garage_cfg.effective_height_cm()
        if ok:
            self._dims_widgets["box_lbl"]["text"] = (
                f"TOTAL ENVELOPE:  {tot_l:.1f}L x {self.garage_cfg.chassis_width_cm:.1f}W x {eff_h:.1f}H cm   [SPEC OK]"
            )
            self._dims_widgets["box_lbl"]["text_fg"] = (0.30, 0.98, 0.50, 1.0)
        else:
            self._dims_widgets["box_lbl"]["text"] = f"VIOLATION: {errs[0]}"
            self._dims_widgets["box_lbl"]["text_fg"] = (1.0, 0.30, 0.25, 1.0)
        self._dims_widgets["note_lbl"]["text"] = (
            f"Wedge H: {self.garage_cfg.bracket_height_cm:.1f}cm | Gap: {self.garage_cfg.bracket_gap_cm:.1f}cm | "
            f"Clr: {self.garage_cfg.bracket_clearance_cm:.1f}cm | Angle: {self.garage_cfg.bracket_angle_deg:.0f} deg"
        )
        self.cb["preview_garage_bot"](self.garage_cfg)

    def close_dimensions_to_garage(self) -> None:
        self.show_garage(self.garage_team, self.garage_cfg.clamped(), return_to=self.garage_return_to)

    def _apply_from_dims(self) -> None:
        self.cb["apply_garage"](self.garage_team, self.garage_cfg.clamped(), self.garage_return_to)

    # ------------------------------------------------------------------
    # LIVE MATCH TELEMETRY HUD
    # ------------------------------------------------------------------
    def show_hud(self, mode_label: str) -> None:
        self.hide_all()
        root = DirectFrame(parent=self.base.aspect2d, frameColor=(0, 0, 0, 0))
        self.hud_root = root
        self._hud.clear()

        sb = DirectFrame(parent=root, frameColor=COL_BG, frameSize=(-0.64, 0.64, -0.112, 0.112), pos=(0, 0, 0.872))
        self._hud["scoreboard"] = sb
        _bar(sb, -0.64, -0.22, 0.107, thickness=0.010, color=COL_TEAM_A)
        _bar(sb, -0.22, 0.22, 0.107, thickness=0.010, color=COL_GOLD)
        _bar(sb, 0.22, 0.64, 0.107, thickness=0.010, color=COL_TEAM_B)
        DirectFrame(parent=sb, frameColor=COL_DIVIDER, frameSize=(-0.002, 0.002, -0.088, 0.088), pos=(-0.22, 0, -0.004))
        DirectFrame(parent=sb, frameColor=COL_DIVIDER, frameSize=(-0.002, 0.002, -0.088, 0.088), pos=(0.22, 0, -0.004))
        self._hud["score_a"] = _lbl(sb, "0", (-0.43, 0, -0.022), scale=0.086, fg=COL_TEAM_A)
        self._hud["score_b"] = _lbl(sb, "0", (0.43, 0, -0.022), scale=0.086, fg=COL_TEAM_B)
        self._hud["clock"] = _lbl(sb, "02:30", (0.0, 0, -0.004), scale=0.070, fg=COL_TEXT)
        self._hud["half"] = _lbl(sb, mode_label, (0.0, 0, -0.080), scale=0.030, fg=COL_GOLD)
        self._hud["goals_a"] = _lbl(sb, "G:0  F:0", (-0.43, 0, -0.084), scale=0.029, fg=COL_MUTED)
        self._hud["goals_b"] = _lbl(sb, "G:0  F:0", (0.43, 0, -0.084), scale=0.029, fg=COL_MUTED)

        callout_bg = DirectFrame(parent=root, frameColor=(0.05, 0.07, 0.11, 0.90), frameSize=(-0.74, 0.74, -0.048, 0.048), pos=(0, 0, 0.695))
        _bar(callout_bg, -0.74, 0.74, 0.044, thickness=0.006, color=COL_GOLD)
        self._hud["callout_bg"] = callout_bg
        self._hud["callout"] = _lbl(callout_bg, "", (0.0, 0, -0.015), scale=0.042, fg=COL_GOLD)
        callout_bg.hide()

        dl_frame = DirectFrame(parent=root, frameColor=COL_BG, frameSize=(-0.36, 0.36, -0.056, 0.056), pos=(0, 0, 0.56))
        self._hud["deadlock_frame"] = dl_frame
        self._hud["deadlock_lbl"] = _lbl(dl_frame, "7s DEADLOCK: 0.0s", (0, 0, 0.015), scale=0.033, fg=(1.0, 0.72, 0.18, 1.0))
        self._hud["deadlock_bar"] = DirectWaitBar(
            parent=dl_frame,
            range=DEADLOCK_LIMIT_SEC,
            value=0.0,
            pos=(0, 0, -0.025),
            scale=0.31,
            barColor=(1.0, 0.38, 0.14, 1.0),
            frameColor=(0.16, 0.18, 0.22, 1.0),
        )
        dl_frame.hide()

        # Lifted cleanly above the bottom hint bar (card bottom = -0.905 vs hint top = -0.928) -> zero corner overlap
        for idx, xpos, col in ((TEAM_A, -0.92, COL_TEAM_A), (TEAM_B, 0.92, COL_TEAM_B)):
            card = DirectFrame(parent=root, frameColor=COL_BG, frameSize=(-0.37, 0.37, -0.150, 0.150), pos=(xpos, 0, -0.755))
            self._hud[f"card_{idx}"] = card
            _bar(card, -0.37, 0.37, 0.145, thickness=0.010, color=col)
            self._hud[f"name_{idx}"] = _lbl(card, "", (-0.34, 0, 0.098), scale=0.033, fg=col, align=TextNode.ALeft)
            self._hud[f"batt_lbl_{idx}"] = _lbl(card, "BATT", (-0.34, 0, 0.036), scale=0.027, fg=COL_MUTED, align=TextNode.ALeft)
            self._hud[f"batt_bar_{idx}"] = DirectWaitBar(
                parent=card, range=100.0, value=100.0, pos=(0.10, 0, 0.044), scale=0.23,
                barColor=(0.22, 0.85, 0.45, 1.0), frameColor=(0.15, 0.18, 0.23, 1.0),
            )
            self._hud[f"int_lbl_{idx}"] = _lbl(card, "ARMOR", (-0.34, 0, -0.028), scale=0.027, fg=COL_MUTED, align=TextNode.ALeft)
            self._hud[f"int_bar_{idx}"] = DirectWaitBar(
                parent=card, range=100.0, value=100.0, pos=(0.10, 0, -0.020), scale=0.23,
                barColor=(0.30, 0.72, 1.0, 1.0), frameColor=(0.15, 0.18, 0.23, 1.0),
            )
            self._hud[f"meta_{idx}"] = _lbl(card, "", (-0.34, 0, -0.106), scale=0.028, fg=COL_TEXT, align=TextNode.ALeft)

        hint_bg = DirectFrame(parent=root, frameColor=(0.05, 0.07, 0.11, 0.90), frameSize=(-1.02, 1.02, -0.032, 0.032), pos=(0, 0, -0.960))
        self._hud["cam_hint"] = _lbl(hint_bg, "", (0.0, 0, -0.011), scale=0.027, fg=COL_TEXT)

    def update_hud(
        self,
        ref: MatchReferee,
        physics: RoboSoccerPhysics,
        cam_name: str,
        tags: List[str],
        use_pad_prompts: bool = False,
    ) -> None:
        if self.hud_root is None:
            return
        # In Goalpost Eye-Level mode, dock scoreboard & telemetry cards to the empty left/right
        # floor margins so BOTH the opponent's goal (top center) and your own wall (bottom) stay 100% clear!
        if "card_0" in self._hud and "card_1" in self._hud and "scoreboard" in self._hud:
            if cam_name == "Goalpost Eye-Level":
                self._hud["scoreboard"].setPos(-1.33, 0, 0.895)
                self._hud["scoreboard"].setScale(0.68)
                self._hud["card_0"].setPos(-1.36, 0, 0.645)
                self._hud["card_0"].setScale(0.88)
                self._hud["card_1"].setPos(1.36, 0, 0.835)
                self._hud["card_1"].setScale(0.88)
                self._hud["callout_bg"].setPos(0, 0, 0.58)
            else:
                self._hud["scoreboard"].setPos(0, 0, 0.872)
                self._hud["scoreboard"].setScale(1.0)
                self._hud["card_0"].setPos(-0.92, 0, -0.755)
                self._hud["card_0"].setScale(1.0)
                self._hud["card_1"].setPos(0.92, 0, -0.755)
                self._hud["card_1"].setScale(1.0)
                self._hud["callout_bg"].setPos(0, 0, 0.695)
        g = self._glyphs()
        self._hud["score_a"]["text"] = str(ref.teams[TEAM_A].score)
        self._hud["score_b"]["text"] = str(ref.teams[TEAM_B].score)
        self._hud["goals_a"]["text"] = f"G:{ref.teams[TEAM_A].goals}  F:{ref.teams[TEAM_A].fouls}"
        self._hud["goals_b"]["text"] = f"G:{ref.teams[TEAM_B].goals}  F:{ref.teams[TEAM_B].fouls}"

        mins = int(ref.clock_sec) // 60
        secs = int(ref.clock_sec) % 60
        self._hud["clock"]["text"] = "FREE" if ref.freeplay else f"{mins:02d}:{secs:02d}"

        if ref.phase == ref.PHASE_WARMUP:
            skip_key = g["confirm"] if use_pad_prompts else "SPACE"
            self._hud["half"]["text"] = f"WARM-UP ({skip_key}: START)"
        elif ref.phase == ref.PHASE_GOAL_REPLAY:
            self._hud["half"]["text"] = "INSTANT REPLAY 0.38x"
        elif ref.phase == ref.PHASE_HALFTIME:
            self._hud["half"]["text"] = "HALFTIME MAINTENANCE BREAK"
        elif ref.phase == ref.PHASE_REPAIR:
            self._hud["half"]["text"] = "REPAIR TIMEOUT"
        elif ref.phase == ref.PHASE_FINISHED:
            self._hud["half"]["text"] = "FULL TIME  |  ROBO SOCCER"
        elif ref.freeplay:
            self._hud["half"]["text"] = "PRACTICE / FREEPLAY"
        else:
            self._hud["half"]["text"] = f"HALF {ref.half} / 2  |  ROBO SOCCER"

        if ref.phase == ref.PHASE_COUNTDOWN:
            cnt = max(1, int(ref.phase_timer) + 1)
            self._hud["callout_bg"].show()
            self._hud["callout"]["text"] = f"KICKOFF IN {cnt}..."
            self._hud["callout"]["text_fg"] = COL_GOLD
        elif ref.phase == ref.PHASE_GOAL_REPLAY:
            skip_key = g["confirm"] if use_pad_prompts else "SPACE"
            self._hud["callout_bg"].show()
            self._hud["callout"]["text"] = f"INSTANT REPLAY 0.38x  —  PRESS [{skip_key}] TO SKIP"
            self._hud["callout"]["text_fg"] = COL_GOLD
        elif ref.callout_timer > 0.0 and ref.callout_text:
            self._hud["callout_bg"].show()
            self._hud["callout"]["text"] = ref.callout_text
            self._hud["callout"]["text_fg"] = ref.callout_color
        else:
            self._hud["callout_bg"].hide()
            self._hud["callout"]["text"] = ""

        if ref.deadlock_timer > 0.35:
            self._hud["deadlock_frame"].show()
            self._hud["deadlock_lbl"]["text"] = f"BALL DEADLOCK: {ref.deadlock_timer:.1f}s / {DEADLOCK_LIMIT_SEC:.0f}s"
            self._hud["deadlock_bar"]["value"] = ref.deadlock_timer
        else:
            self._hud["deadlock_frame"].hide()

        for idx in (TEAM_A, TEAM_B):
            bot = physics.bots[idx]
            st = ref.teams[idx]
            ipct = bot.integrity_pct()
            bpct = bot.battery_pct
            self._hud[f"name_{idx}"]["text"] = f"{st.name} [{tags[idx]}]"
            self._hud[f"batt_lbl_{idx}"]["text"] = f"BAT {bot.live_voltage:4.1f}V"
            bbar = self._hud[f"batt_bar_{idx}"]
            bbar["value"] = bpct
            bbar["barColor"] = (0.95, 0.25, 0.20, 1.0) if bpct < 20 else (
                (0.95, 0.78, 0.18, 1.0) if bpct < 45 else (0.22, 0.85, 0.45, 1.0)
            )
            self._hud[f"int_lbl_{idx}"]["text"] = f"INT {ipct:3.0f}%"
            ibar = self._hud[f"int_bar_{idx}"]
            ibar["value"] = ipct
            ibar["barColor"] = (0.95, 0.25, 0.20, 1.0) if ipct < 30 else (
                (0.95, 0.75, 0.18, 1.0) if ipct < 60 else (0.30, 0.72, 1.0, 1.0)
            )
            warn_tags = []
            if bot.motor_temp_c >= 80.0:
                warn_tags.append("HOT!")
            if bot.left_drive_hp < bot.right_drive_hp - 0.12:
                warn_tags.append("PULL-L")
            elif bot.right_drive_hp < bot.left_drive_hp - 0.12:
                warn_tags.append("PULL-R")
            elif bot.bracket_bend_cm > 0.25:
                warn_tags.append("BENT")
            warn_str = f"  |  {' '.join(warn_tags)}" if warn_tags else ""
            self._hud[f"meta_{idx}"]["text"] = (
                f"Spd: {bot.speed_mps():.2f} m/s  |  Reset: {st.free_resets_left}  |  Fouls: {st.fouls}{warn_str}"
            )

        if use_pad_prompts:
            self._hud["cam_hint"]["text"] = (
                f"[{g['camera']}] Cam: {cam_name}  |  [{g['reset']}] Reset  [{g['repair']}] Repair  "
                f"[{g['confirm']}] Skip  [{g['mute']}] Mute  [{g['pause']}] Pause"
            )
        else:
            self._hud["cam_hint"]["text"] = (
                f"[C] Cam: {cam_name}  |  [R] P1 Reset  [T] P1 Repair  |  "
                f"[RShift] P2 Reset  [P] P2 Repair  |  [M] Mute  [Esc] Pause"
            )

    # ------------------------------------------------------------------
    # IN-MATCH PAUSE MENU (Start / Options / Esc)
    # ------------------------------------------------------------------
    def show_pause_overlay(self, cam_name: str, gamepad_mode: str) -> None:
        if self.pause_root is not None:
            return
        g = self._glyphs()
        panel = DirectFrame(parent=self.base.aspect2d, frameColor=COL_PANEL, frameSize=(-0.64, 0.64, -0.58, 0.58), pos=(0, 0, -0.01))
        self.pause_root = panel
        self._pause_widgets.clear()

        _bar(panel, -0.64, 0.64, 0.574, thickness=0.012, color=COL_GOLD)
        _lbl(panel, "MATCH PAUSED", (0, 0, 0.445), scale=0.060, fg=COL_GOLD)
        _bar(panel, -0.52, 0.52, 0.388, thickness=0.003, color=COL_DIVIDER)
        # Uniform 1.04 button width across all Pause Menu actions
        b_res = _btn(panel, "RESUME MATCH", (0, 0, 0.275), self.cb["resume_match"], scale=0.046, width=22.6, color=COL_BTN_ACCENT)
        b_cam = _btn(panel, f"Camera: {cam_name}", (0, 0, 0.125), self.cb["cycle_camera_from_pause"], scale=0.040, width=26.0)
        b_gp = _btn(
            panel,
            f"P1 Pad: {GAMEPAD_MODE_LABELS[gamepad_mode]}",
            (0, 0, -0.015),
            self.cb["cycle_p1_gamepad_mode"],
            scale=0.035,
            width=29.7,
        )
        b_rst = _btn(panel, "RESTART MATCH", (0, 0, -0.165), self.cb["start_match"], scale=0.042, width=24.8)
        b_menu = _btn(panel, "MAIN MENU", (0, 0, -0.310), self.cb["return_menu"], scale=0.042, width=24.8, color=COL_BTN_WARN)
        _bar(panel, -0.52, 0.52, -0.415, thickness=0.003, color=COL_DIVIDER)
        footer_lbl = _lbl(panel, "", (0, 0, -0.485), scale=0.029, fg=COL_MUTED)

        self._pause_widgets["cam_btn"] = b_cam
        self._pause_widgets["gp_btn"] = b_gp
        self._pause_widgets["footer"] = footer_lbl
        self.refresh_prompt_hints()

        self.nav.set_items(
            [
                NavItem(b_res, "button", COL_BTN_ACCENT, self.cb["resume_match"]),
                NavItem(b_cam, "button", COL_BTN, self.cb["cycle_camera_from_pause"], self.cb["cycle_camera_from_pause"], self.cb["cycle_camera_from_pause"]),
                NavItem(b_gp, "button", COL_BTN, self.cb["cycle_p1_gamepad_mode"], self.cb["cycle_p1_gamepad_mode"], self.cb["cycle_p1_gamepad_mode"]),
                NavItem(b_rst, "button", COL_BTN, self.cb["start_match"]),
                NavItem(b_menu, "button", COL_BTN_WARN, self.cb["return_menu"]),
            ],
            default_index=0,
        )

    def update_pause_labels(self, cam_name: str, gamepad_mode: str) -> None:
        if self.pause_root is None:
            return
        if "cam_btn" in self._pause_widgets:
            self._pause_widgets["cam_btn"]["text"] = f"Camera: {cam_name}"
        if "gp_btn" in self._pause_widgets:
            self._pause_widgets["gp_btn"]["text"] = f"P1 Pad: {GAMEPAD_MODE_LABELS[gamepad_mode]}"

    def hide_pause_overlay(self) -> None:
        if self.pause_root is not None:
            self.pause_root.destroy()
            self.pause_root = None
            self._pause_widgets.clear()
            self.nav.clear()

    # ------------------------------------------------------------------
    # HALFTIME MAINTENANCE PIT-STOP
    # ------------------------------------------------------------------
    def show_halftime_overlay(self, ref: MatchReferee) -> None:
        if self.halftime_root is not None:
            return
        panel = DirectFrame(parent=self.base.aspect2d, frameColor=COL_PANEL, frameSize=(-0.74, 0.74, -0.56, 0.56), pos=(0, 0, -0.01))
        self.halftime_root = panel
        self._halftime_widgets.clear()
        _bar(panel, -0.74, 0.74, 0.554, thickness=0.012, color=COL_GOLD)
        _lbl(panel, "HALFTIME MAINTENANCE BREAK", (0, 0, 0.43), scale=0.058, fg=COL_GOLD)

        # Team-colored score banner sub-card
        _subcard(panel, -0.66, 0.66, 0.20, 0.36)
        _lbl(panel, ref.teams[TEAM_A].name, (-0.16, 0, 0.265), scale=0.038, fg=COL_TEAM_A, align=TextNode.ARight)
        _lbl(panel, f"{ref.teams[TEAM_A].score}  —  {ref.teams[TEAM_B].score}", (0.0, 0, 0.260), scale=0.048, fg=COL_TEXT)
        _lbl(panel, ref.teams[TEAM_B].name, (0.16, 0, 0.265), scale=0.038, fg=COL_TEAM_B, align=TextNode.ALeft)

        _lbl(
            panel,
            "Both bots receive FREE 100% structural repair & fresh batteries.\nYou may also re-tune your bot specs before 2nd Half!",
            (0, 0, 0.11),
            scale=0.034,
            fg=COL_MUTED,
        )
        self._halftime_widgets["timer"] = _lbl(panel, "Auto-start in 60s", (0, 0, -0.025), scale=0.040, fg=COL_GOLD)
        b_a = _btn(panel, "RE-TUNE TEAM A", (-0.34, 0, -0.155), self.cb["open_garage"], extra_args=[TEAM_A, "halftime"], scale=0.040, width=16.0)
        b_b = _btn(panel, "RE-TUNE TEAM B", (0.34, 0, -0.155), self.cb["open_garage"], extra_args=[TEAM_B, "halftime"], scale=0.040, width=16.0)
        b_go = _btn(panel, "START 2ND HALF NOW", (0, 0, -0.320), self.cb["start_second_half"], scale=0.050, width=22.0, color=COL_BTN_ACCENT)
        _bar(panel, -0.64, 0.64, -0.435, thickness=0.003, color=COL_DIVIDER)
        self._halftime_widgets["footer"] = _lbl(panel, "", (0, 0, -0.495), scale=0.028, fg=COL_MUTED)
        self.refresh_prompt_hints()
        self.nav.set_items(
            [
                NavItem(b_a, "button", COL_BTN, lambda: self.cb["open_garage"](TEAM_A, "halftime"), on_right=lambda: self.nav.move(1)),
                NavItem(b_b, "button", COL_BTN, lambda: self.cb["open_garage"](TEAM_B, "halftime"), on_left=lambda: self.nav.move(-1)),
                NavItem(b_go, "button", COL_BTN_ACCENT, self.cb["start_second_half"]),
            ],
            default_index=2,
        )

    def update_halftime_overlay(self, ref: MatchReferee) -> None:
        if self.halftime_root is not None and "timer" in self._halftime_widgets:
            self._halftime_widgets["timer"]["text"] = f"Maintenance window: {int(ref.phase_timer)}s remaining"

    def hide_halftime_overlay(self) -> None:
        if self.halftime_root is not None:
            self.halftime_root.destroy()
            self.halftime_root = None
            self._halftime_widgets.clear()
            self.nav.clear()

    # ------------------------------------------------------------------
    # MID-MATCH REPAIR TIMEOUT PIT-STOP (-1 PT / 10 SIM SEC)
    # ------------------------------------------------------------------
    def show_repair_overlay(self, ref: MatchReferee) -> None:
        if self.repair_root is not None or ref.repair_team is None:
            return
        team = ref.repair_team
        t_col = COL_TEAM_A if team == TEAM_A else COL_TEAM_B
        panel = DirectFrame(parent=self.base.aspect2d, frameColor=COL_PANEL, frameSize=(-0.70, 0.70, -0.52, 0.52), pos=(0, 0, -0.01))
        self.repair_root = panel
        self._repair_widgets.clear()
        _bar(panel, -0.70, 0.70, 0.514, thickness=0.012, color=t_col)
        _lbl(panel, f"REPAIR TIMEOUT — {ref.teams[team].name}", (0, 0, 0.395), scale=0.050, fg=COL_GOLD)
        _lbl(panel, "Competition Rule: -1 Point per 10 simulated seconds (max 3 min)", (0, 0, 0.305), scale=0.031, fg=COL_MUTED)

        # Live pit-stop telemetry card with sleek Integrity & Battery progress bars
        _subcard(panel, -0.62, 0.62, -0.175, 0.250)
        self._repair_widgets["int_lbl"] = _lbl(panel, "ARMOR INTEGRITY", (-0.56, 0, 0.185), scale=0.030, fg=COL_TEXT, align=TextNode.ALeft)
        self._repair_widgets["int_val"] = _lbl(panel, "100.0%", (0.56, 0, 0.185), scale=0.030, fg=COL_TEAM_A, align=TextNode.ARight)
        self._repair_widgets["int_bar"] = DirectWaitBar(
            parent=panel, range=100.0, value=100.0, pos=(0.0, 0, 0.135), scale=0.56,
            frameSize=(-1.0, 1.0, -0.034, 0.034),
            barColor=(0.30, 0.72, 1.0, 1.0), frameColor=(0.15, 0.18, 0.23, 1.0),
        )
        self._repair_widgets["bat_lbl"] = _lbl(panel, "BATTERY CHARGE", (-0.56, 0, 0.055), scale=0.030, fg=COL_TEXT, align=TextNode.ALeft)
        self._repair_widgets["bat_val"] = _lbl(panel, "100.0%", (0.56, 0, 0.055), scale=0.030, fg=COL_TEAM_B, align=TextNode.ARight)
        self._repair_widgets["bat_bar"] = DirectWaitBar(
            parent=panel, range=100.0, value=100.0, pos=(0.0, 0, 0.005), scale=0.56,
            frameSize=(-1.0, 1.0, -0.034, 0.034),
            barColor=(0.22, 0.85, 0.45, 1.0), frameColor=(0.15, 0.18, 0.23, 1.0),
        )
        self._repair_widgets["stats"] = _lbl(panel, "", (0, 0, -0.080), scale=0.030, fg=COL_MUTED)
        self._repair_widgets["penalty"] = _lbl(panel, "", (0, 0, -0.140), scale=0.034, fg=COL_GOLD)

        b_res = _btn(panel, "RESUME MATCH NOW", (0, 0, -0.285), self.cb["finish_repair"], scale=0.048, width=21.0, color=COL_BTN_ACCENT)
        _bar(panel, -0.60, 0.60, -0.395, thickness=0.003, color=COL_DIVIDER)
        self._repair_widgets["footer"] = _lbl(panel, "", (0, 0, -0.455), scale=0.028, fg=COL_MUTED)
        self.refresh_prompt_hints()
        self.nav.set_items([NavItem(b_res, "button", COL_BTN_ACCENT, self.cb["finish_repair"])], default_index=0)

    def update_repair_overlay(self, ref: MatchReferee, physics: RoboSoccerPhysics) -> None:
        if self.repair_root is None or ref.repair_team is None:
            return
        t = ref.repair_team
        bot = physics.bots[t]
        ipct = bot.integrity_pct()
        bpct = bot.battery_pct
        self._repair_widgets["int_val"]["text"] = f"{ipct:5.1f}%"
        self._repair_widgets["int_bar"]["value"] = ipct
        self._repair_widgets["bat_val"]["text"] = f"{bpct:5.1f}%"
        self._repair_widgets["bat_bar"]["value"] = bpct
        self._repair_widgets["stats"]["text"] = (
            f"Repair Time Used: {ref.teams[t].repair_sec_used:5.1f}s / {MAX_REPAIR_TIMEOUT_SEC:.0f}s   |   "
            f"This Pit-Stop: {ref.repair_sim_elapsed:.1f} sim sec"
        )
        pen = ref.repair_penalties_charged
        self._repair_widgets["penalty"]["text"] = f"Points Deducted: {_fmt_penalty(pen, 'pts')}"
        self._repair_widgets["penalty"]["text_fg"] = (1.0, 0.40, 0.25, 1.0) if pen > 0 else COL_GOLD

    def hide_repair_overlay(self) -> None:
        if self.repair_root is not None:
            self.repair_root.destroy()
            self.repair_root = None
            self._repair_widgets.clear()
            self.nav.clear()

    # ------------------------------------------------------------------
    # POST-MATCH SUMMARY
    # ------------------------------------------------------------------
    def show_summary(self, ref: MatchReferee) -> None:
        if self.summary_root is not None:
            return
        panel = DirectFrame(parent=self.base.aspect2d, frameColor=COL_PANEL, frameSize=(-0.82, 0.82, -0.60, 0.60), pos=(0, 0, -0.01))
        self.summary_root = panel
        self._summary_widgets.clear()
        _bar(panel, -0.82, 0.82, 0.594, thickness=0.012, color=COL_GOLD)
        _lbl(panel, "MATCH COMPLETE — ROBO SOCCER 3D", (0, 0, 0.470), scale=0.054, fg=COL_GOLD)
        _lbl(panel, ref.finish_reason, (0, 0, 0.365), scale=0.042, fg=(0.35, 0.98, 0.52, 1.0))

        # Clean columnar scoreboard table (eliminates proportional-font pipe drift & -0 formatting)
        _subcard(panel, -0.74, 0.74, -0.145, 0.285)
        col_x = {"team": -0.70, "score": -0.02, "goals": 0.22, "fouls": 0.46, "repair": 0.70}
        _lbl(panel, "TEAM", (col_x["team"], 0, 0.220), scale=0.028, fg=COL_MUTED, align=TextNode.ALeft)
        _lbl(panel, "SCORE", (col_x["score"], 0, 0.220), scale=0.028, fg=COL_MUTED, align=TextNode.ARight)
        _lbl(panel, "GOALS", (col_x["goals"], 0, 0.220), scale=0.028, fg=COL_MUTED, align=TextNode.ARight)
        _lbl(panel, "FOULS", (col_x["fouls"], 0, 0.220), scale=0.028, fg=COL_MUTED, align=TextNode.ARight)
        _lbl(panel, "REPAIR", (col_x["repair"], 0, 0.220), scale=0.028, fg=COL_MUTED, align=TextNode.ARight)
        _bar(panel, -0.70, 0.70, 0.185, thickness=0.003, color=COL_DIVIDER)

        sa, sb = ref.teams[TEAM_A], ref.teams[TEAM_B]
        for row_idx, (st, t_col, z_row) in enumerate(((sa, COL_TEAM_A, 0.095), (sb, COL_TEAM_B, -0.055))):
            goals_str = f"{st.goals} (+{st.goals * 10})" if st.goals > 0 else "0 (0 pts)"
            fouls_str = f"{st.fouls} ({_fmt_penalty(st.fouls, '')})" if st.fouls > 0 else "0 (0 pts)"
            rep_str = _fmt_penalty(st.repair_penalty_pts, "pts")
            _lbl(panel, st.name, (col_x["team"], 0, z_row), scale=0.034, fg=t_col, align=TextNode.ALeft)
            _lbl(panel, str(st.score), (col_x["score"], 0, z_row), scale=0.038, fg=COL_TEXT, align=TextNode.ARight)
            _lbl(panel, goals_str, (col_x["goals"], 0, z_row), scale=0.031, fg=COL_TEXT, align=TextNode.ARight)
            _lbl(
                panel,
                fouls_str,
                (col_x["fouls"], 0, z_row),
                scale=0.031,
                fg=(1.0, 0.45, 0.35, 1.0) if st.fouls > 0 else COL_MUTED,
                align=TextNode.ARight,
            )
            _lbl(
                panel,
                rep_str,
                (col_x["repair"], 0, z_row),
                scale=0.031,
                fg=(1.0, 0.45, 0.35, 1.0) if st.repair_penalty_pts > 0 else COL_MUTED,
                align=TextNode.ARight,
            )
            if row_idx == 0:
                _bar(panel, -0.70, 0.70, 0.025, thickness=0.002, color=COL_DIVIDER)

        b_rem = _btn(panel, "REMATCH", (-0.36, 0, -0.320), self.cb["start_match"], scale=0.048, width=14.0, color=COL_BTN_ACCENT)
        b_menu = _btn(panel, "MAIN MENU", (0.36, 0, -0.320), self.cb["return_menu"], scale=0.048, width=14.0, color=COL_BTN)
        _bar(panel, -0.70, 0.70, -0.440, thickness=0.003, color=COL_DIVIDER)
        self._summary_widgets["footer"] = _lbl(panel, "", (0, 0, -0.505), scale=0.029, fg=COL_MUTED)
        self.refresh_prompt_hints()
        self.nav.set_items(
            [
                NavItem(b_rem, "button", COL_BTN_ACCENT, self.cb["start_match"], on_right=lambda: self.nav.move(1)),
                NavItem(b_menu, "button", COL_BTN, self.cb["return_menu"], on_left=lambda: self.nav.move(-1)),
            ],
            default_index=0,
        )
