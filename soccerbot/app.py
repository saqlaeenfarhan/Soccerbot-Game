"""Main Panda3D ShowBase application for the Robo Soccer 3D Simulator."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Optional

from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight,
    AntialiasAttrib,
    DirectionalLight,
    Filename,
    KeyboardButton,
    NodePath,
    Point3,
    PointLight,
    TransparencyAttrib,
    Vec3,
    Vec4,
    WindowProperties,
    loadPrcFileData,
)

from .ai import SoccerBotAI
from .audio import CompetitionAudio
from .bot_config import GAMEPAD_MODES, BotConfig, load_all_presets
from .constants import (
    ARENA_HALF_L,
    ARENA_HALF_W,
    GOAL_DEPTH,
    GOAL_HALF_W,
    TEAM_A,
    TEAM_B,
)
from .controls import InputManager
from .fx import CollisionFXManager
from .geometry import build_arena_visuals, build_ball_visual, build_ball_xray_ring, build_bot_visual
from .physics import RoboSoccerPhysics
from .referee import MatchReferee
from .replay import GoalReplayRecorder
from .textures import load_competition_textures
from .ui import GameUI

CAMERA_MODES = ("Sideline Broadcast", "Goalpost Eye-Level", "Behind-Bot Chase")


class RoboSoccerApp(ShowBase):
    """Orchestrates 3D scene, cameras, 3D physics, AI, competition referee, audio, and UI."""

    def __init__(self) -> None:
        if sys.platform == "win32":
            try:
                import ctypes

                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                    "RoboSoccer3D.Simulator"
                )
            except Exception:
                pass

        prc_lines = [
            "window-title Robo Soccer 3D Simulator",
            "win-size 1366 768",
            "framebuffer-multisample 1",
            "multisamples 4",
            "sync-video 1",
        ]
        icon_path = Path(__file__).resolve().parent.parent / "assets" / "soccerbot.ico"
        if icon_path.exists():
            prc_lines.append(
                f"icon-filename {Filename.fromOsSpecific(str(icon_path)).getFullpath()}"
            )

        loadPrcFileData("", "\n".join(prc_lines))
        super().__init__()
        self.disableMouse()
        self.camLens.setNear(0.1)
        self.render.setAntialias(AntialiasAttrib.MMultisample)
        self.render.setShaderAuto()
        self.setBackgroundColor(0.11, 0.13, 0.17, 1.0)

        self.cache_dir = Path(__file__).resolve().parent.parent / ".cache"
        self.textures = load_competition_textures(self.loader, self.cache_dir / "textures")
        self.audio = CompetitionAudio(self, self.cache_dir / "audio")
        self.inputs = InputManager(self)

        # Lighting & competition hall arena
        self._setup_lights()
        self.arena_np = build_arena_visuals(self.render, self.textures)
        self._west_wall_fade_np = self.arena_np.find("**/west_near_wall_fade")
        self.ball_xray_ring = build_ball_xray_ring(self.render)
        self._near_wall_fade: float = 0.0
        self.fx = CollisionFXManager(self.render)

        # Load starting bot configs from presets (Blue Wedge for Team A, Green U-Cradle for Team B)
        presets = load_all_presets()
        by_name = {p.name: p for p in presets}
        pa = by_name.get("NRC Blue Wedge", presets[0])
        pb = by_name.get("Green U-Cradle Striker", presets[1] if len(presets) > 1 else presets[0])
        self.cfg_a: BotConfig = BotConfig.from_dict(pa.to_dict())
        self.cfg_b: BotConfig = BotConfig.from_dict(pb.to_dict())

        # App mode: "menu" | "garage" | "match"
        self.screen_state: str = "menu"
        self.paused: bool = False
        self.camera_idx: int = 0
        self.sim_time: float = 0.0
        self._menu_orbit_angle: float = 0.0
        self._space_was_down: bool = False
        self._last_prompt_source: str = "keyboard"
        self._shake_trauma: float = 0.0
        self._last_spark_t: float = 0.0
        self._match_cam_pos: Optional[Point3] = None
        self._match_cam_look: Optional[Point3] = None
        self._replay_side_x: float = 1.0
        self._replay_side_y: float = -1.0
        self._replay_cam_pos: Optional[Point3] = None
        self._replay_cam_look: Optional[Point3] = None

        # Active match objects
        self.physics: Optional[RoboSoccerPhysics] = None
        self.referee: Optional[MatchReferee] = None
        self.ai_b: Optional[SoccerBotAI] = None
        self.replay = GoalReplayRecorder()
        self.bot_visuals: List[Optional[NodePath]] = [None, None]
        self.bot_wheels: List[List[NodePath]] = [[], []]
        self.bot_leds: List[Optional[NodePath]] = [None, None]
        self.ball_visual: Optional[NodePath] = None

        # Garage 3D live preview node & smart auto-focus camera state
        self.garage_stage: Optional[NodePath] = None
        self.garage_bot_np: Optional[NodePath] = None
        self.garage_view_mode: str = "spin"  # "spin" | "front" | "side" | "top"
        self._garage_bot_h: float = -125.0
        self._garage_cam_pos: Point3 = Point3(-0.28, -1.18, 0.96)
        self._garage_cam_look: Point3 = Point3(-0.24, 0.0, 0.62)

        # UI
        self.ui = GameUI(
            self,
            callbacks={
                "start_match": self.start_match,
                "open_garage": self.open_garage,
                "preview_garage_bot": self.preview_garage_bot,
                "set_garage_view": self.set_garage_view,
                "apply_garage": self.apply_garage,
                "start_second_half": self.start_second_half,
                "finish_repair": self.finish_repair_timeout,
                "resume_match": self.resume_match,
                "cycle_camera_from_pause": self._cycle_camera_from_pause,
                "cycle_p1_gamepad_mode": self._cycle_p1_gamepad_mode,
                "set_prompt_mode": self._set_prompt_mode,
                "get_prompt_glyphs": self.inputs.prompt_glyphs,
                "is_gamepad_active": self.inputs.is_gamepad_active,
                "return_menu": self.return_to_menu,
                "quit": self.userExit,
            },
        )

        # Global hotkeys (all mark keyboard as last active input device)
        self.accept("c", self._on_key_hotkey, [self._cycle_camera])
        self.accept("m", self._on_key_hotkey, [self._toggle_mute])
        self.accept("r", self._on_key_hotkey, [self._request_reset, TEAM_A])
        self.accept("rshift", self._on_key_hotkey, [self._request_reset, TEAM_B])
        self.accept("backspace", self._on_key_hotkey, [self._request_reset, TEAM_B])
        self.accept("t", self._on_key_hotkey, [self._request_repair, TEAM_A])
        self.accept("p", self._on_key_hotkey, [self._request_repair, TEAM_B])
        self.accept("space", self._on_key_hotkey, [self._on_space])
        self.accept("escape", self._on_key_hotkey, [self._on_escape])

        # Build demo bots on the field for live background menu scene
        self._init_match_world(freeplay=True)
        self.return_to_menu()

        self.taskMgr.add(self._update_task, "main_loop")

    def _setup_lights(self) -> None:
        amb = AmbientLight("ambient")
        amb.setColor(Vec4(0.46, 0.48, 0.52, 1.0))
        self.render.setLight(self.render.attachNewNode(amb))

        key = DirectionalLight("hall_key_light")
        key.setColor(Vec4(0.96, 0.95, 0.92, 1.0))
        key.setShadowCaster(True, 2048, 2048)
        key.getLens().setFilmSize(5.5, 4.0)
        key.getLens().setNearFar(0.5, 12.0)
        key_np = self.render.attachNewNode(key)
        key_np.setPos(1.2, -2.6, 4.4)
        key_np.lookAt(0, 0, 0)
        self.render.setLight(key_np)

        rim = PointLight("hall_rim")
        rim.setColor(Vec4(0.32, 0.38, 0.48, 1.0))
        rim_np = self.render.attachNewNode(rim)
        rim_np.setPos(-2.2, 2.4, 2.6)
        self.render.setLight(rim_np)

    def _clear_match_visuals(self) -> None:
        for i in range(2):
            if self.bot_visuals[i] is not None:
                self.bot_visuals[i].removeNode()
                self.bot_visuals[i] = None
            self.bot_wheels[i] = []
            self.bot_leds[i] = None
        if self.ball_visual is not None:
            self.ball_visual.removeNode()
            self.ball_visual = None
        if self.physics is not None:
            self.physics.cleanup()
            self.physics = None

    def _rebuild_bot_visual(self, team: int) -> None:
        if self.physics is None:
            return
        if self.bot_visuals[team] is not None:
            self.bot_visuals[team].removeNode()
        cfg = self.cfg_a if team == TEAM_A else self.cfg_b
        vis, wheels, led = build_bot_visual(self.render, cfg, self.textures, f"bot_{team}")
        self.bot_visuals[team] = vis
        self.bot_wheels[team] = wheels
        self.bot_leds[team] = led

    def _init_match_world(self, freeplay: bool = False) -> None:
        self._clear_match_visuals()
        self.physics = RoboSoccerPhysics(self.render, self.cfg_a, self.cfg_b)
        self.ball_visual = build_ball_visual(self.render, self.textures)
        self._rebuild_bot_visual(TEAM_A)
        self._rebuild_bot_visual(TEAM_B)
        self._sync_visuals_from_physics()
        self.replay.clear()

        self.ai_b = SoccerBotAI(
            TEAM_B,
            difficulty=self.ui.ai_difficulty,
            playstyle=self.ui.ai_playstyle,
        )
        self.referee = MatchReferee(
            name_a=self.cfg_a.name,
            name_b=self.cfg_b.name,
            freeplay=freeplay,
            enable_warmup=self.ui.enable_warmup and not freeplay,
            enable_replay=self.ui.enable_replay,
            half_duration_sec=self.ui.half_duration_sec,
            enable_fouls=self.ui.enable_fouls,
        )
        self.fx.clear()
        self._shake_trauma = 0.0
        self._match_cam_pos = None
        self._match_cam_look = None
        self._replay_cam_pos = None
        self._replay_cam_look = None

    # ------------------------------------------------------------------
    # SCREEN TRANSITIONS
    # ------------------------------------------------------------------
    def return_to_menu(self) -> None:
        self._destroy_garage_stage()
        self.audio.silence_motors()
        self.replay.stop_playback()
        self.fx.clear()
        self._reset_near_wall_visibility()
        self._shake_trauma = 0.0
        self._match_cam_pos = None
        self._match_cam_look = None
        self.paused = False
        self.screen_state = "menu"
        self.ui.show_main_menu(self.cfg_a, self.cfg_b)

    def pause_match(self) -> None:
        if self.screen_state != "match" or self.paused:
            return
        if self.referee and self.referee.phase in (
            MatchReferee.PHASE_HALFTIME,
            MatchReferee.PHASE_REPAIR,
            MatchReferee.PHASE_FINISHED,
        ):
            return
        self.paused = True
        self._shake_trauma = 0.0
        self.audio.silence_motors()
        self.ui.show_pause_overlay(CAMERA_MODES[self.camera_idx], self.cfg_a.gamepad_mode)

    def resume_match(self) -> None:
        if not self.paused:
            return
        self.paused = False
        self.ui.hide_pause_overlay()

    def _cycle_camera_from_pause(self) -> None:
        self.camera_idx = (self.camera_idx + 1) % len(CAMERA_MODES)
        self.ui.update_pause_labels(CAMERA_MODES[self.camera_idx], self.cfg_a.gamepad_mode)

    def _cycle_p1_gamepad_mode(self) -> None:
        idx = (GAMEPAD_MODES.index(self.cfg_a.gamepad_mode) + 1) % len(GAMEPAD_MODES)
        self.cfg_a.gamepad_mode = GAMEPAD_MODES[idx]
        if self.physics is not None:
            self.physics.bots[TEAM_A].cfg.gamepad_mode = self.cfg_a.gamepad_mode
        self.ui.update_pause_labels(CAMERA_MODES[self.camera_idx], self.cfg_a.gamepad_mode)

    def _set_prompt_mode(self, mode: str) -> None:
        self.inputs.prompt_override = mode

    def _cycle_garage_view(self) -> None:
        order = [("front", "FRONT"), ("side", "SIDE"), ("top", "TOP"), ("spin", "3/4 SPIN")]
        modes = [m for m, _ in order]
        cur = modes.index(self.garage_view_mode) if self.garage_view_mode in modes else 0
        nxt_mode, nxt_label = order[(cur + 1) % len(order)]
        self.ui._select_preview_view(nxt_mode, nxt_label)

    def open_garage(self, team: int, return_to: str = "menu") -> None:
        self.audio.silence_motors()
        self._reset_near_wall_visibility()
        self.screen_state = "garage"
        self.garage_view_mode = "spin"
        self._garage_bot_h = -125.0
        self._garage_cam_pos = Point3(-0.28, -1.16, 0.95)
        self._garage_cam_look = Point3(-0.24, 0.0, 0.62)
        cfg = self.cfg_a if team == TEAM_A else self.cfg_b
        self._create_garage_stage()
        self.ui.show_garage(team, cfg, return_to=return_to)

    def set_garage_view(self, view_mode: str) -> None:
        if view_mode in ("spin", "front", "side", "top"):
            self.garage_view_mode = view_mode

    def _create_garage_stage(self) -> None:
        self._destroy_garage_stage()
        self.garage_stage = self.render.attachNewNode("garage_stage")
        # Place preview pedestal slightly above arena center with clean dark turntable disk
        self.garage_stage.setPos(0.0, 0.0, 0.55)
        from .geometry import make_cylinder
        make_cylinder(
            self.garage_stage,
            "turntable_disk",
            radius=0.28,
            length=0.024,
            axis="z",
            segments=32,
            pos=(0, 0, -0.012),
            color=(0.15, 0.18, 0.24, 1.0),
        )

    def _destroy_garage_stage(self) -> None:
        if self.garage_stage is not None:
            self.garage_stage.removeNode()
            self.garage_stage = None
            self.garage_bot_np = None

    def preview_garage_bot(self, cfg: BotConfig) -> None:
        if self.garage_stage is None:
            return
        if self.garage_bot_np is not None:
            self.garage_bot_np.removeNode()
        self.garage_bot_np, _, _ = build_bot_visual(self.garage_stage, cfg, self.textures, "garage_preview")
        self.garage_bot_np.setScale(1.45)
        self.garage_bot_np.setH(self._garage_bot_h)

    def apply_garage(self, team: int, new_cfg: BotConfig, return_to: str) -> None:
        if team == TEAM_A:
            self.cfg_a = new_cfg
        else:
            self.cfg_b = new_cfg

        self._destroy_garage_stage()
        if return_to == "halftime" and self.physics is not None and self.referee is not None:
            self.physics.bots[team].rebuild(new_cfg)
            self.referee.teams[team].name = new_cfg.name
            self._rebuild_bot_visual(team)
            self._sync_visuals_from_physics()
            self.screen_state = "match"
            self.ui.show_hud("HALFTIME")
            self.ui.show_halftime_overlay(self.referee)
        else:
            if self.physics is not None:
                self.physics.bots[team].rebuild(new_cfg)
                self._rebuild_bot_visual(team)
                self._sync_visuals_from_physics()
            self.return_to_menu()

    def start_match(self) -> None:
        self._destroy_garage_stage()
        self.paused = False
        self.inputs.refresh_gamepads()
        freeplay = self.ui.game_mode == "freeplay"
        self._init_match_world(freeplay=freeplay)
        self.screen_state = "match"
        self.ui.show_hud("PRACTICE" if freeplay else "HALF 1 / 2")
        self.audio.play("whistle_short", volume=0.55)

    def start_second_half(self) -> None:
        if self.referee and self.physics:
            self.ui.hide_halftime_overlay()
            self.replay.clear()
            self.referee.start_second_half(self.physics)

    def finish_repair_timeout(self) -> None:
        if self.referee and self.physics:
            self._shake_trauma = 0.0
            self.ui.hide_repair_overlay()
            self.replay.clear()
            self.referee.finish_repair_timeout(self.physics)

    # ------------------------------------------------------------------
    # HOTKEYS
    # ------------------------------------------------------------------
    def _on_key_hotkey(self, fn, *args) -> None:
        self.inputs.mark_keyboard_used()
        # Do not hijack letters/hotkeys while the user is typing in Garage's Bot Name box!
        if self.ui.is_text_entry_focused():
            if fn == self._on_escape:
                self.ui.unfocus_text_entry()
            return
        fn(*args)

    def _cycle_camera(self) -> None:
        if self.screen_state == "garage":
            self._cycle_garage_view()
        elif self.screen_state == "match":
            if self.paused:
                self._cycle_camera_from_pause()
            else:
                self.camera_idx = (self.camera_idx + 1) % len(CAMERA_MODES)

    def _toggle_mute(self) -> None:
        muted = self.audio.toggle_mute()
        if self.referee:
            self.referee.set_callout("AUDIO MUTED" if muted else "AUDIO UNMUTED", (0.75, 0.85, 1.0, 1.0), 1.4)

    def _request_reset(self, team: int) -> None:
        if self.screen_state != "match" or self.paused or not self.referee or not self.physics:
            return
        if team == TEAM_B and self.ui.game_mode != "local_2p":
            return
        self.replay.clear()
        self.referee.request_free_reset(team, self.physics)

    def _request_repair(self, team: int) -> None:
        if self.screen_state != "match" or self.paused or not self.referee or not self.physics:
            return
        if team == TEAM_B and self.ui.game_mode != "local_2p":
            return
        if self.referee.start_repair_timeout(team, self.physics):
            self._shake_trauma = 0.0
            self.audio.silence_motors()
            self.ui.show_repair_overlay(self.referee)

    def _on_space(self) -> None:
        if self.screen_state != "match" or self.paused or not self.referee or not self.physics:
            return
        if self.referee.phase == MatchReferee.PHASE_WARMUP:
            self.referee.skip_warmup(self.physics)
        elif self.referee.phase in (MatchReferee.PHASE_GOAL_CELEBRATION, MatchReferee.PHASE_GOAL_REPLAY):
            self.replay.stop_playback()
            self.referee.finish_goal_replay(self.physics)
        elif self.referee.phase == MatchReferee.PHASE_HALFTIME:
            self.start_second_half()
        elif self.referee.phase == MatchReferee.PHASE_REPAIR:
            self.finish_repair_timeout()

    def _on_escape(self) -> None:
        if self.screen_state == "match":
            if self.paused:
                self.resume_match()
            elif self.referee and self.referee.phase == MatchReferee.PHASE_FINISHED:
                self.return_to_menu()
            elif self.referee and self.referee.phase == MatchReferee.PHASE_REPAIR:
                self.finish_repair_timeout()
            elif self.referee and self.referee.phase == MatchReferee.PHASE_HALFTIME:
                return
            else:
                self.pause_match()
        elif self.screen_state == "garage":
            if self.ui.dims_root is not None:
                self.ui.close_dimensions_to_garage()
            elif self.ui.garage_return_to == "halftime" and self.referee is not None:
                # Discard unsaved edits on Esc/Back (matching Main Menu behavior) and return to Halftime
                self._destroy_garage_stage()
                self.screen_state = "match"
                self.ui.show_hud("HALFTIME")
                self.ui.show_halftime_overlay(self.referee)
            else:
                self.return_to_menu()

    def _handle_pad_actions(self, dt: float) -> None:
        """Dispatch discrete Xbox/PlayStation button presses and D-Pad/Left-Stick navigation."""
        for ev in self.inputs.poll_actions(dt):
            act = ev.action
            team = TEAM_A if ev.pad_idx == 0 else TEAM_B

            if act == "mute":
                self._toggle_mute()
                continue

            if self.screen_state == "menu":
                if act == "pause":
                    self.start_match()
                else:
                    self.ui.nav.handle_action(act)
                continue

            if self.screen_state == "garage":
                if act == "back":
                    self._on_escape()
                elif act == "camera":
                    self._cycle_garage_view()
                elif act == "pause":
                    if self.ui.dims_root is not None:
                        self.ui._apply_from_dims()
                    else:
                        self.ui._apply_garage()
                else:
                    self.ui.nav.handle_action(act)
                continue

            # --- MATCH SCREEN ---
            if self.paused:
                if act in ("pause", "back"):
                    self.resume_match()
                elif act == "camera":
                    self._cycle_camera_from_pause()
                else:
                    self.ui.nav.handle_action(act)
                continue

            if not self.referee or not self.physics:
                continue

            # Active modal overlays during match (Halftime, Repair Timeout, Post-Match Summary)
            if self.referee.phase in (
                MatchReferee.PHASE_HALFTIME,
                MatchReferee.PHASE_REPAIR,
                MatchReferee.PHASE_FINISHED,
            ):
                if act == "pause" and self.referee.phase == MatchReferee.PHASE_FINISHED:
                    self.return_to_menu()
                elif act == "back" and self.referee.phase == MatchReferee.PHASE_REPAIR:
                    self.finish_repair_timeout()
                elif act == "back" and self.referee.phase == MatchReferee.PHASE_FINISHED:
                    self.return_to_menu()
                else:
                    self.ui.nav.handle_action(act)
                continue

            # Live match actions (PLAYING, WARMUP, COUNTDOWN, GOAL_CELEBRATION, GOAL_REPLAY)
            self.inputs.reset_nav_repeat()
            if act == "pause":
                self.pause_match()
            elif act == "camera":
                self._cycle_camera()
            elif act == "confirm":
                self._on_space()
            elif act == "reset":
                self._request_reset(team)
            elif act == "repair":
                self._request_repair(team)

    # ------------------------------------------------------------------
    # MAIN LOOP
    # ------------------------------------------------------------------
    def _update_task(self, task):
        dt = min(globalClock.getDt(), 0.05)  # noqa: F821 (Panda3D builtin)
        self.sim_time += dt

        self._handle_pad_actions(dt)

        # Refresh menu/garage/pause prompts immediately whenever the last active input device flips
        if self.inputs.active_input_source != self._last_prompt_source:
            self._last_prompt_source = self.inputs.active_input_source
            self.ui.refresh_prompt_hints()

        if self.screen_state == "menu":
            self._update_menu_camera(dt)
            return task.cont

        if self.screen_state == "garage":
            self._update_garage_camera(dt)
            return task.cont

        # --- ACTIVE MATCH LOOP ---
        if not self.physics or not self.referee:
            return task.cont

        if self.paused:
            self._shake_trauma = 0.0
            self.audio.silence_motors()
            self._update_match_camera(dt)
            return task.cont

        ref = self.referee
        phys = self.physics

        # Direct keyboard polling fallback for Space so replay skip works even if GUI focus swallowed the event
        if self.mouseWatcherNode is not None:
            space_down = self.mouseWatcherNode.isButtonDown(KeyboardButton.space())
            if space_down and not self._space_was_down and not self.ui.is_text_entry_focused():
                if ref.phase in (MatchReferee.PHASE_GOAL_CELEBRATION, MatchReferee.PHASE_GOAL_REPLAY):
                    self._on_space()
            self._space_was_down = space_down

        # Trigger pending goal replay
        if ref.pending_replay_request:
            ref.pending_replay_request = False
            if not self.replay.start_playback():
                ref.finish_goal_replay(phys)
            else:
                # Lock replay camera side from final goal-end ball position so camera never flips mid-replay
                end_ball = self.replay.clip[-1].ball_pos if self.replay.clip else phys.ball_np.getPos()
                self._replay_side_x = 1.0 if end_ball.x >= 0.0 else -1.0
                self._replay_side_y = -1.0 if end_ball.y >= 0.0 else 1.0
                self._replay_cam_pos = None
                self._replay_cam_look = None

        # 1. Replay Playback Mode
        if ref.phase == MatchReferee.PHASE_GOAL_REPLAY:
            self._shake_trauma = 0.0
            self.audio.silence_motors()
            self.fx.update(dt)
            frame = self.replay.step_playback(dt)
            if frame is None:
                self._match_cam_pos = None
                self._match_cam_look = None
                ref.finish_goal_replay(phys)
            else:
                self._apply_replay_frame(frame)
                self._update_replay_camera(frame.ball_pos, dt)
            self._update_hud_and_audio_events()
            return task.cont

        # 2. Paused phases (Halftime / Repair / Finished)
        if ref.phase == MatchReferee.PHASE_HALFTIME:
            self._shake_trauma = 0.0
            self.audio.silence_motors()
            self.fx.update(dt)
            ref.update(dt, phys, None)
            if ref.phase != MatchReferee.PHASE_HALFTIME:
                self.ui.hide_halftime_overlay()
            else:
                self.ui.show_halftime_overlay(ref)
                self.ui.update_halftime_overlay(ref)
            self._update_match_camera(dt)
            self._update_hud_and_audio_events()
            return task.cont

        if ref.phase == MatchReferee.PHASE_REPAIR:
            self._shake_trauma = 0.0
            self.audio.silence_motors()
            self.fx.update(dt)
            ref.update(dt, phys, None)
            if ref.phase != MatchReferee.PHASE_REPAIR:
                self.ui.hide_repair_overlay()
                self.replay.clear()
            else:
                self.ui.show_repair_overlay(ref)
                self.ui.update_repair_overlay(ref, phys)
            self._update_match_camera(dt)
            self._update_hud_and_audio_events()
            return task.cont

        if ref.phase == MatchReferee.PHASE_FINISHED:
            self._shake_trauma = 0.0
            self.audio.silence_motors()
            self.ui.show_summary(ref)
            self._update_match_camera(dt)
            self._update_hud_and_audio_events()
            return task.cont

        # 3. Live Physics Step (WARMUP / COUNTDOWN / PLAYING / GOAL_CELEBRATION)
        can_drive = ref.phase in (MatchReferee.PHASE_PLAYING, MatchReferee.PHASE_WARMUP, MatchReferee.PHASE_GOAL_CELEBRATION)
        if can_drive:
            cmd_a = self.inputs.get_player_tracks(0, self.cfg_a.control_mode, self.cfg_a.gamepad_mode)
            if self.ui.game_mode == "local_2p":
                cmd_b = self.inputs.get_player_tracks(1, self.cfg_b.control_mode, self.cfg_b.gamepad_mode)
            elif self.ui.game_mode == "freeplay":
                # Gentle AI sparring partner in freeplay (or idle if Rookie not chasing)
                cmd_b = (0.0, 0.0)
            else:
                cmd_b = self.ai_b.compute_tracks(
                    phys.bots[TEAM_B],
                    phys.bots[TEAM_A],
                    phys.ball_np.getPos(),
                    phys.ball_body.getLinearVelocity(),
                    dt,
                )
        else:
            cmd_a = (0.0, 0.0)
            cmd_b = (0.0, 0.0)

        # Keep Left-Stick driving from priming hold-to-repeat nav timers before an overlay opens
        self.inputs.reset_nav_repeat()

        # AI auto-calls repair timeout if completely disabled/dead battery with time left
        if (
            self.ui.game_mode == "vs_ai"
            and ref.phase == MatchReferee.PHASE_PLAYING
            and ref.clock_sec > 25.0
            and (phys.bots[TEAM_B].battery_pct <= 0.1 or phys.bots[TEAM_B].integrity <= 0.1)
        ):
            if ref.start_repair_timeout(TEAM_B, phys):
                self._shake_trauma = 0.0
                self.audio.silence_motors()
                self.ui.show_repair_overlay(ref)
                return task.cont

        drain_batt = ref.phase == MatchReferee.PHASE_PLAYING and not ref.freeplay
        apply_dmg = ref.phase == MatchReferee.PHASE_PLAYING and not ref.freeplay
        report = phys.step(dt, (cmd_a, cmd_b), drain_battery=drain_batt, apply_damage=apply_dmg)

        # Record frames (including 4WD wheel spin angles) for slow-mo goal replay
        if ref.phase in (MatchReferee.PHASE_PLAYING, MatchReferee.PHASE_GOAL_CELEBRATION):
            self.replay.record(
                dt,
                phys.bots[TEAM_A].np,
                phys.bots[TEAM_B].np,
                phys.ball_np,
                wheel_spins=(
                    phys.bots[TEAM_A].wheel_spin_l,
                    phys.bots[TEAM_A].wheel_spin_r,
                    phys.bots[TEAM_B].wheel_spin_l,
                    phys.bots[TEAM_B].wheel_spin_r,
                ),
            )

        # Advance referee state machine
        ref.update(dt, phys, report)

        # Dynamic motor audio, material-specific impacts, wall scrape, 3D sparks, tire dust, & camera shake
        for i, cmd in enumerate((cmd_a, cmd_b)):
            effort = 0.5 * (abs(cmd[0]) + abs(cmd[1]))
            self.audio.update_motor(i, effort, phys.bots[i].speed_mps(), phys.bots[i].live_voltage)
            if report.bot_drift_intensity[i] > 0.25:
                bot = phys.bots[i]
                rear_pos = bot.np.getPos() - bot.forward_vec() * 0.08
                self.fx.maybe_spawn_tire_dust(i, rear_pos, bot.body.getLinearVelocity(), report.bot_drift_intensity[i])
            if report.bot_overheat[i] > 0.15:
                bot = phys.bots[i]
                top_pos = bot.np.getPos() + Vec3(0.0, 0.0, 0.06)
                self.fx.maybe_spawn_tire_dust(i, top_pos, Vec3(0.0, 0.0, 0.25), report.bot_overheat[i] * 0.9)

        self.audio.update_wall_scrape(max(report.wall_slide_speeds))

        if report.bot_collision_speed > 0.35:
            kind = "metal" if report.bot_impact_is_metal else "acrylic"
            self.audio.play_impact(self.sim_time, report.bot_collision_speed, is_ball=False, kind=kind)
            if (
                report.bot_impact_is_metal
                and report.bot_collision_speed > 0.92
                and report.bot_impact_pos is not None
                and (self.sim_time - self._last_spark_t) > 0.14
            ):
                self._last_spark_t = self.sim_time
                self.fx.spawn_sparks(
                    report.bot_impact_pos,
                    intensity=report.bot_collision_speed / 1.5,
                    both_metal=report.bot_impact_both_metal,
                )
            if report.bot_collision_speed > 1.25:
                self._shake_trauma = min(1.0, self._shake_trauma + min(0.55, (report.bot_collision_speed - 1.05) * 0.26))

        if report.pinch_shot_speed > 0.5:
            self.audio.play_impact(self.sim_time, max(report.pinch_shot_speed, 1.8), is_ball=True)
        elif report.ball_hit_speed > 0.25:
            self.audio.play_impact(self.sim_time, report.ball_hit_speed, is_ball=True)
        if report.ball_wall_hit_speed > 0.40:
            self.audio.play_impact(self.sim_time, report.ball_wall_hit_speed * 0.85, is_ball=True)
        for ws in report.wall_hit_speeds:
            if ws > 0.55:
                self.audio.play_impact(self.sim_time, ws * 0.9, is_ball=False, kind="wood")
                if ws > 1.55:
                    self._shake_trauma = min(1.0, self._shake_trauma + min(0.32, (ws - 1.4) * 0.14))

        self.fx.update(dt)
        self._sync_visuals_from_physics()
        self._update_match_camera(dt)
        self._update_hud_and_audio_events()
        return task.cont

    def _update_hud_and_audio_events(self) -> None:
        if not self.referee or not self.physics:
            return
        for ev in self.referee.pop_audio_events():
            self.audio.play(ev, volume=0.72)
        if self.inputs.is_gamepad_active():
            tag_a = "P1-PAD"
        else:
            tag_a = "P1-TANK" if self.cfg_a.control_mode == "tank" else "P1-RC"
        if self.ui.game_mode == "local_2p":
            if self.inputs.is_gamepad_active() and len(self.inputs.gamepads) >= 2:
                tag_b = "P2-PAD"
            else:
                tag_b = "P2-TANK" if self.cfg_b.control_mode == "tank" else "P2-RC"
        elif self.ui.game_mode == "freeplay":
            tag_b = "SPARRING"
        else:
            tag_b = f"AI-{self.ui.ai_difficulty[:3].upper()}"
        self.ui.update_hud(
            self.referee,
            self.physics,
            CAMERA_MODES[self.camera_idx],
            [tag_a, tag_b],
            use_pad_prompts=self.inputs.is_gamepad_active(),
        )

    def _sync_visuals_from_physics(self) -> None:
        if not self.physics:
            return
        for idx, bot in enumerate(self.physics.bots):
            vis = self.bot_visuals[idx]
            if vis is None:
                continue
            # Visual root sits at z=0 relative to bottom of chassis; rigid body origin is at z=com_z
            q = bot.np.getQuat()
            offset = q.xform(Vec3(0.0, 0.0, -bot.com_z))
            vis.setPos(bot.np.getPos() + offset)
            vis.setQuat(q)

            # Roll wheels properly around local Y-axle (setR, NOT setP!)
            # Left wheels are indices 0,2 (+Y); Right wheels are indices 1,3 (-Y)
            wheels = self.bot_wheels[idx]
            for wi, wnp in enumerate(wheels):
                spin = bot.wheel_spin_l if (wi % 2 == 0) else bot.wheel_spin_r
                wnp.setR(math.degrees(spin) % 360.0)

            # Status LED color reflects live battery/integrity
            led = self.bot_leds[idx]
            if led is not None:
                health = min(bot.battery_pct, bot.integrity_pct())
                if health < 15.0:
                    led.setColor(1.0, 0.15, 0.12, 1.0)
                elif health < 45.0:
                    led.setColor(1.0, 0.78, 0.14, 1.0)
                else:
                    led.setColor(0.20, 1.0, 0.35, 1.0)

        if self.ball_visual is not None:
            self.ball_visual.setPos(self.physics.ball_np.getPos())
            self.ball_visual.setQuat(self.physics.ball_np.getQuat())

    def _apply_replay_frame(self, frame) -> None:
        if not self.physics:
            return
        bot_states = (
            (frame.pos_a, frame.quat_a, frame.spin_al, frame.spin_ar),
            (frame.pos_b, frame.quat_b, frame.spin_bl, frame.spin_br),
        )
        for idx, (pos, quat, spin_l, spin_r) in enumerate(bot_states):
            vis = self.bot_visuals[idx]
            if vis is not None:
                offset = quat.xform(Vec3(0.0, 0.0, -self.physics.bots[idx].com_z))
                vis.setPos(pos + offset)
                vis.setQuat(quat)
            # Replay exact recorded 4WD wheel roll angles around Y-axle
            for wi, wnp in enumerate(self.bot_wheels[idx]):
                spin = spin_l if (wi % 2 == 0) else spin_r
                wnp.setR(math.degrees(spin) % 360.0)
        if self.ball_visual is not None:
            self.ball_visual.setPos(frame.ball_pos)
            self.ball_visual.setQuat(frame.ball_quat)

    # ------------------------------------------------------------------
    # CAMERAS
    # ------------------------------------------------------------------
    def _update_menu_camera(self, dt: float) -> None:
        self._menu_orbit_angle += dt * 0.22
        r = 3.15
        cx = math.cos(self._menu_orbit_angle) * r * 0.75 + 0.35
        cy = -2.35 + math.sin(self._menu_orbit_angle) * 0.45
        self.camera.setPos(cx, cy, 1.85)
        self.camera.lookAt(0.35, 0.0, 0.05)

    def _update_garage_camera(self, dt: float) -> None:
        # Smoothly frame the bot on the right half based on active preview mode (front / side / top / spin)
        if self.garage_view_mode == "front":
            # Dead-on close-up FRONT elevation so Wedge Height, Ground Clearance, Span & Ball Pocket are crystal-clear!
            target_h = -90.0
            des_pos = Point3(-0.22, -1.04, 0.70)
            des_look = Point3(-0.22, 0.0, 0.61)
        elif self.garage_view_mode == "side":
            # Crisp SIDE profile showing Chassis Length, Body Height, Wheel Diameter & Bracket Depth
            target_h = 0.0
            des_pos = Point3(-0.24, -1.16, 0.72)
            des_look = Point3(-0.18, 0.0, 0.62)
        elif self.garage_view_mode == "top":
            # High TOP-DOWN inspection view showing Chassis Width, Inward Pocket Depth & Bracket Angle Theta
            target_h = -90.0
            des_pos = Point3(-0.24, -0.26, 1.48)
            des_look = Point3(-0.24, 0.0, 0.58)
        else:
            # Smooth 3/4 turntable showcase spin
            self._garage_bot_h = (self._garage_bot_h + dt * 34.0) % 360.0
            target_h = self._garage_bot_h
            des_pos = Point3(-0.28, -1.16, 0.95)
            des_look = Point3(-0.24, 0.0, 0.62)

        blend = min(1.0, dt * 10.0)
        if self.garage_view_mode != "spin":
            # Shortest angular interpolation to target heading
            diff = ((target_h - self._garage_bot_h + 180.0) % 360.0) - 180.0
            self._garage_bot_h = (self._garage_bot_h + diff * blend) % 360.0

        if self.garage_bot_np is not None:
            self.garage_bot_np.setH(self._garage_bot_h)

        self._garage_cam_pos = self._garage_cam_pos + (des_pos - self._garage_cam_pos) * blend
        self._garage_cam_look = self._garage_cam_look + (des_look - self._garage_cam_look) * blend
        self.camera.setPos(self._garage_cam_pos)
        self.camera.lookAt(self._garage_cam_look)

    def _update_replay_camera(self, ball_pos: Point3, dt: float = 1.0 / 60.0) -> None:
        cam_x = max(-2.6, min(2.6, ball_pos.x - self._replay_side_x * 0.85))
        cam_y = self._replay_side_y * 1.18
        des_pos = Point3(cam_x, cam_y, 0.72)
        des_look = Point3(ball_pos.x, ball_pos.y, 0.06)
        if self._replay_cam_pos is None or self._replay_cam_look is None:
            self._replay_cam_pos = des_pos
            self._replay_cam_look = des_look
        else:
            blend = min(1.0, dt * 8.0)
            self._replay_cam_pos = self._replay_cam_pos + (des_pos - self._replay_cam_pos) * blend
            self._replay_cam_look = self._replay_cam_look + (des_look - self._replay_cam_look) * blend
        self.camera.setPos(self._replay_cam_pos)
        self.camera.lookAt(self._replay_cam_look)

    def _compute_chase_camera(self, bot) -> tuple[Point3, Point3]:
        """Compute Behind-Bot Chase camera position & look target with goal-roof, wall, and table clearance."""
        p = bot.np.getPos()
        fwd = bot.forward_vec()
        fwd.z = 0.0
        if fwd.lengthSquared() < 1e-4:
            fwd = Vec3(1, 0, 0)
        fwd.normalize()

        # Pull chase distance slightly tighter and lift elevation when backed near/into either goal box
        in_goal_corridor = abs(p.y) < (GOAL_HALF_W + 0.36)
        near_end_goal = in_goal_corridor and abs(p.x) > (ARENA_HALF_L - 0.38)
        chase_dist = 0.85
        chase_z = 0.52

        des = p - fwd * chase_dist + Vec3(0.0, 0.0, chase_z)

        # Prevent clipping/peeking into goal box roof (z ~ 0.18 m) or crossbar when backed into/near goal
        cam_behind_goal = abs(des.x) > (ARENA_HALF_L - 0.08) and abs(des.y) < (GOAL_HALF_W + 0.45)
        if near_end_goal or cam_behind_goal:
            # Smooth factor 0..1 based on how far behind the goal line the camera wants to sit
            over_x = max(0.0, abs(des.x) - (ARENA_HALF_L - 0.20))
            goal_t = min(1.0, over_x / (GOAL_DEPTH + 0.45))
            if near_end_goal:
                goal_t = max(goal_t, min(1.0, (abs(p.x) - (ARENA_HALF_L - 0.38)) / 0.38))
            chase_dist = 0.85 - 0.22 * goal_t
            chase_z = 0.52 + 0.44 * goal_t
            des = p - fwd * chase_dist + Vec3(0.0, 0.0, chase_z)
            # Keep camera from retreating too far behind the goal back wall
            max_goal_cam_x = ARENA_HALF_L + GOAL_DEPTH + 0.32
            if abs(des.x) > max_goal_cam_x:
                des.x = math.copysign(max_goal_cam_x, des.x)

        # Gentle lift when camera sits outside arena perimeter walls so 5-inch walls don't block bot view
        if abs(des.x) > ARENA_HALF_L or abs(des.y) > ARENA_HALF_W:
            des.z = max(des.z, 0.62)

        # Clear the north-side referee table (x in [-0.6, 0.6], y in [1.79, 2.34], z = 0.54)
        if des.y > (ARENA_HALF_W + 0.55) and abs(des.x) < 0.82:
            des.z = max(des.z, 0.88)

        # Clamp strictly within hall bounds and safe floor clearance
        des.x = max(-3.8, min(3.8, des.x))
        des.y = max(-3.5, min(3.5, des.y))
        des.z = max(0.42, des.z)

        look = Point3(
            max(-(ARENA_HALF_L + 0.15), min(ARENA_HALF_L + 0.15, p.x + fwd.x * 0.45)),
            max(-ARENA_HALF_W, min(ARENA_HALF_W, p.y + fwd.y * 0.45)),
            max(0.05, p.z + 0.05),
        )
        return des, look

    def _reset_near_wall_visibility(self) -> None:
        self._near_wall_fade = 0.0
        if self._west_wall_fade_np is not None and not self._west_wall_fade_np.isEmpty():
            self._west_wall_fade_np.setTransparency(TransparencyAttrib.MNone)
            self._west_wall_fade_np.setColorScale(1.0, 1.0, 1.0, 1.0)
            self._west_wall_fade_np.setDepthWrite(True)
        if self.ball_xray_ring is not None:
            self.ball_xray_ring.hide()
        self.camLens.setFov(40.0)

    def _update_near_wall_visibility(self, dt: float, ball_pos: Point3) -> None:
        """In Goalpost Eye-Level mode, fade Team A's near wall & show a ball ring when the ball hugs that wall."""
        in_eye_level = (
            self.screen_state == "match"
            and CAMERA_MODES[self.camera_idx] == "Goalpost Eye-Level"
            and self.referee is not None
            and self.referee.phase != MatchReferee.PHASE_GOAL_REPLAY
        )
        if in_eye_level:
            # Start fading at x = -0.72 m, full translucent glass cutaway by x <= -1.18 m
            target = max(0.0, min(1.0, (-0.72 - ball_pos.x) / 0.46))
        else:
            target = 0.0

        self._near_wall_fade += (target - self._near_wall_fade) * min(1.0, dt * 10.0)
        if self._near_wall_fade < 0.01 and target == 0.0:
            self._reset_near_wall_visibility()
            return

        if self._west_wall_fade_np is not None and not self._west_wall_fade_np.isEmpty():
            alpha = 1.0 - 0.76 * self._near_wall_fade
            self._west_wall_fade_np.setTransparency(TransparencyAttrib.MAlpha)
            self._west_wall_fade_np.setColorScale(1.0, 1.0, 1.0, alpha)
            self._west_wall_fade_np.setDepthWrite(False)

        if self.ball_xray_ring is not None:
            if self._near_wall_fade > 0.02:
                self.ball_xray_ring.show()
                self.ball_xray_ring.setPos(ball_pos.x, ball_pos.y, max(0.014, ball_pos.z * 0.45))
                pulse = 1.0 + 0.09 * math.sin(self.sim_time * 7.5)
                self.ball_xray_ring.setScale(pulse)
                self.ball_xray_ring.setColorScale(1.0, 0.88, 0.18, 0.90 * self._near_wall_fade)
            else:
                self.ball_xray_ring.hide()

    def _update_match_camera(self, dt: float) -> None:
        if not self.physics:
            return
        bp = self.physics.ball_np.getPos()
        self._update_near_wall_visibility(dt, bp)
        mode = CAMERA_MODES[self.camera_idx]

        if mode == "Sideline Broadcast":
            self.camLens.setFov(40.0)
            # Classic operator sideline view showing both goals clearly
            des_pos = Point3(bp.x * 0.22, -3.05, 2.15)
            des_look = Point3(bp.x * 0.28, bp.y * 0.16, 0.04)
            pos_rate, look_rate = 6.0, 8.0

        elif mode == "Goalpost Eye-Level":
            # Slightly elevated standing view (~2.15m) behind YOUR Team A goalpost (-X),
            # with a natural wider eye FOV so your near side wall + corners stay in view alongside the enemy goal!
            self.camLens.setFov(49.0)
            des_pos = Point3(-3.50, bp.y * 0.12, 2.15)
            des_look = Point3(-0.34, bp.y * 0.14, 0.04)
            pos_rate, look_rate = 6.0, 8.0

        else:
            self.camLens.setFov(40.0)
            # Behind-Bot Chase (tracks Team A) with goal-roof & obstacle clearance
            des_pos, des_look = self._compute_chase_camera(self.physics.bots[TEAM_A])
            pos_rate, look_rate = 8.5, 11.0

        if self._match_cam_pos is None:
            self._match_cam_pos = Point3(self.camera.getPos())
        if self._match_cam_look is None:
            self._match_cam_look = des_look

        pos_blend = min(1.0, dt * pos_rate)
        look_blend = min(1.0, dt * look_rate)
        self._match_cam_pos = self._match_cam_pos + (des_pos - self._match_cam_pos) * pos_blend
        self._match_cam_look = self._match_cam_look + (des_look - self._match_cam_look) * look_blend

        # Apply subtle damped camera shake additively on top of unshaken base position (always decays!)
        shake_offset = Vec3(0.0, 0.0, 0.0)
        if self._shake_trauma > 0.01:
            amp = 0.042 * (self._shake_trauma ** 2)
            shake_offset = Vec3(
                math.sin(self.sim_time * 58.0) * amp,
                math.cos(self.sim_time * 47.0) * amp,
                math.sin(self.sim_time * 66.0) * amp * 0.55,
            )
            self._shake_trauma = max(0.0, self._shake_trauma - dt * 3.8)
        else:
            self._shake_trauma = 0.0

        self.camera.setPos(self._match_cam_pos + shake_offset)
        self.camera.lookAt(self._match_cam_look)
