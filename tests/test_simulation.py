"""Automated headless verification tests for Robo Soccer 3D Simulator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from panda3d.core import NodePath, Point3, Vec3

from soccerbot.ai import AI_DIFFICULTIES, AI_PLAYSTYLES, SoccerBotAI
from soccerbot.audio import ensure_audio_assets
from soccerbot.bot_config import BRACKET_SHAPES, BotConfig, load_all_presets, save_bot_preset
from soccerbot.constants import (
    ARENA_HALF_L,
    DEADLOCK_LIMIT_SEC,
    HALF_DURATION_SEC,
    POINTS_PER_FOUL,
    POINTS_PER_GOAL,
    TEAM_A,
    TEAM_B,
)
from soccerbot.controls import (
    PROMPT_GLYPHS,
    compute_gamepad_tracks,
    detect_controller_family,
    mix_rc_to_tracks,
)
from soccerbot.fx import CollisionFXManager
from soccerbot.geometry import build_arena_visuals, build_ball_visual, build_bot_visual
from soccerbot.physics import CollisionReport, RoboSoccerPhysics
from soccerbot.referee import MatchReferee
from soccerbot.replay import GoalReplayRecorder
from soccerbot.textures import (
    _make_arena_floor,
    _make_ball_texture,
    _make_chassis_texture,
    _make_hall_floor,
    _make_wall_banner,
)


class TestRoboSoccerRulesAndPhysics(unittest.TestCase):
    def test_rulebook_validation_limits(self) -> None:
        valid = BotConfig()
        ok, errs = valid.validate()
        self.assertTrue(ok, f"Default bot should be valid: {errs}")

        # Grabbing angle < 90 deg must fail
        bad_angle = BotConfig(bracket_angle_deg=75.0)
        ok, errs = bad_angle.validate()
        self.assertFalse(ok)
        self.assertTrue(any("90" in e for e in errs))

        # Bracket length > 20 cm must fail
        bad_len = BotConfig(bracket_length_cm=22.5)
        ok, _ = bad_len.validate()
        self.assertFalse(ok)

        # Weight > 3.0 kg must fail
        bad_wt = BotConfig(weight_kg=3.4)
        ok, _ = bad_wt.validate()
        self.assertFalse(ok)

        # Voltage outside 12-24V must fail
        bad_v = BotConfig(voltage_v=28.0)
        ok, _ = bad_v.validate()
        self.assertFalse(ok)

        # Clamped config must always pass rulebook validation
        ok, errs = bad_angle.clamped().validate()
        self.assertTrue(ok, f"Clamped bot must pass: {errs}")

    def test_json_preset_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "test_bot.json"
            cfg = BotConfig(name="Test Striker", bracket_shape="u_cradle", voltage_v=22.5, weight_kg=2.3)
            save_bot_preset(cfg, fp)
            self.assertTrue(fp.exists())
            loaded = BotConfig.from_dict(__import__("json").loads(fp.read_text(encoding="utf-8")))
            self.assertEqual(loaded.name, "Test Striker")
            self.assertEqual(loaded.bracket_shape, "u_cradle")
            self.assertAlmostEqual(loaded.voltage_v, 22.5, places=1)

        presets = load_all_presets()
        self.assertGreaterEqual(len(presets), 4)

    def test_procedural_textures_and_audio(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for fn, name in (
                (_make_arena_floor, "arena.png"),
                (_make_wall_banner, "banner.png"),
                (_make_hall_floor, "hall.png"),
                (_make_ball_texture, "ball.png"),
                (_make_chassis_texture, "chassis.png"),
            ):
                p = d / name
                fn(p)
                self.assertTrue(p.exists() and p.stat().st_size > 1000)

            wavs = ensure_audio_assets(d / "wavs")
            self.assertIn("motor_loop", wavs)
            self.assertIn("whistle_double", wavs)
            self.assertIn("goal_horn", wavs)
            for wp in wavs.values():
                self.assertTrue(wp.exists() and wp.stat().st_size > 500)

    def test_procedural_3d_geometry_all_brackets(self) -> None:
        root = NodePath("test_scene")
        arena = build_arena_visuals(root, {})
        self.assertFalse(arena.isEmpty())
        ball = build_ball_visual(root, {})
        self.assertFalse(ball.isEmpty())
        for shape in BRACKET_SHAPES:
            cfg = BotConfig(bracket_shape=shape, bracket_angle_deg=105.0, bracket_length_cm=18.0)
            vis, wheels, led = build_bot_visual(root, cfg, {}, shape)
            self.assertFalse(vis.isEmpty())
            self.assertEqual(len(wheels), 4)
            self.assertFalse(led.isEmpty())

    def test_physics_driving_and_goal_scoring(self) -> None:
        root = NodePath("phys_test")
        cfg_a = BotConfig(bracket_shape="u_cradle", voltage_v=22.0, weight_kg=2.4)
        cfg_b = BotConfig(bracket_shape="wedge", voltage_v=20.0, weight_kg=2.5)
        phys = RoboSoccerPhysics(root, cfg_a, cfg_b)

        # Move Team B out of the way and let Team A sprint straight through the ball into East (+X) goal
        phys.bots[TEAM_B].reset_pose(Point3(0.5, 0.72, 0.035), 180.0)
        start_x = phys.bots[TEAM_A].np.getX()

        scored = None
        for _ in range(260):  # ~4.3s at 60 Hz
            rep = phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=True, apply_damage=True)
            if rep.goal_scored_by is not None:
                scored = rep.goal_scored_by
                break

        self.assertGreater(phys.bots[TEAM_A].np.getX(), start_x + 0.5)
        self.assertEqual(scored, TEAM_A, "Team A driving straight through kickoff ball should score in +X goal")
        self.assertLess(phys.bots[TEAM_A].battery_pct, 100.0, "Driving should consume battery")
        phys.cleanup()

    def test_rear_hit_foul_and_damage(self) -> None:
        root = NodePath("foul_test")
        phys = RoboSoccerPhysics(root, BotConfig(voltage_v=24.0, weight_kg=2.8), BotConfig(weight_kg=2.0))
        # Position Bot B facing +X ahead of Bot A; Bot A charges straight into Bot B's rear
        phys.bots[TEAM_A].reset_pose(Point3(-0.45, 0.0, 0.035), 0.0)
        phys.bots[TEAM_B].reset_pose(Point3(0.25, 0.0, 0.035), 0.0)
        phys.ball_np.setPos(0.0, 0.75, 0.04)

        foul_offender = None
        for _ in range(90):
            rep = phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=True, apply_damage=True)
            if rep.rear_foul_offender is not None:
                foul_offender = rep.rear_foul_offender
                break

        self.assertEqual(foul_offender, TEAM_A, "Hitting opponent from behind must trigger rear-hit foul")
        self.assertLess(phys.bots[TEAM_B].integrity_pct(), 100.0, "Hard rear hit must deal structural damage")
        phys.cleanup()

    def test_referee_deadlock_resets_repair_and_dq(self) -> None:
        root = NodePath("ref_test")
        phys = RoboSoccerPhysics(root, BotConfig(), BotConfig())
        ref = MatchReferee("BlueBot", "GreenBot", freeplay=False, enable_warmup=False, enable_replay=False)
        ref.phase = MatchReferee.PHASE_PLAYING

        # 1. Free reset (1st free, 2nd foul -1 pt) — must reset BOTH bots and ball to starting positions!
        phys.bots[TEAM_A].reset_pose(Point3(0.3, 0.4, 0.035), 45.0)
        phys.bots[TEAM_B].reset_pose(Point3(-0.2, -0.3, 0.035), 110.0)
        phys.ball_np.setPos(0.8, -0.5, 0.04)
        ref.request_free_reset(TEAM_A, phys)
        self.assertEqual(ref.teams[TEAM_A].free_resets_left, 0)
        self.assertEqual(ref.teams[TEAM_A].score, 0)
        self.assertAlmostEqual(phys.bots[TEAM_A].np.getX(), -0.92, places=2)
        self.assertAlmostEqual(phys.bots[TEAM_B].np.getX(), 0.92, places=2)
        self.assertAlmostEqual(phys.ball_np.getX(), 0.0, places=2)
        self.assertAlmostEqual(phys.ball_np.getY(), 0.0, places=2)

        ref.phase = MatchReferee.PHASE_PLAYING
        ref.request_free_reset(TEAM_A, phys)
        self.assertEqual(ref.teams[TEAM_A].score, POINTS_PER_FOUL)
        self.assertEqual(ref.teams[TEAM_A].fouls, 1)

        # 2. Goal awards +10 points
        ref.phase = MatchReferee.PHASE_PLAYING
        ref.update(0.05, phys, CollisionReport(goal_scored_by=TEAM_A))
        self.assertEqual(ref.teams[TEAM_A].goals, 1)
        self.assertEqual(ref.teams[TEAM_A].score, POINTS_PER_GOAL + POINTS_PER_FOUL)

        # 3. 7-second deadlock triggers full restart (both bots + ball to starting marks)
        ref.phase = MatchReferee.PHASE_PLAYING
        phys.ball_np.setPos(0.6, 0.4, 0.04)
        for _ in range(72):
            ref.update(0.1, phys, CollisionReport(both_pushing_ball=True))
        self.assertEqual(ref.phase, MatchReferee.PHASE_COUNTDOWN)
        self.assertIn("DEADLOCK", ref.callout_text)
        self.assertAlmostEqual(phys.ball_np.getX(), 0.0, places=2)
        self.assertAlmostEqual(phys.bots[TEAM_A].np.getX(), -0.92, places=2)
        self.assertAlmostEqual(phys.bots[TEAM_B].np.getX(), 0.92, places=2)

        # 3b. Tangled bots referee restart resets BOTH bots AND ball to starting marks
        ref.phase = MatchReferee.PHASE_PLAYING
        phys.bots[TEAM_A].reset_pose(Point3(0.2, 0.2, 0.035), 30.0)
        phys.bots[TEAM_B].reset_pose(Point3(0.4, 0.2, 0.035), 210.0)
        phys.ball_np.setPos(-0.7, 0.5, 0.04)
        for _ in range(38):
            ref.update(0.1, phys, CollisionReport(bots_in_contact=True, both_pushing_ball=False))
        self.assertEqual(ref.phase, MatchReferee.PHASE_COUNTDOWN)
        self.assertAlmostEqual(phys.ball_np.getX(), 0.0, places=2)
        self.assertAlmostEqual(phys.bots[TEAM_A].np.getX(), -0.92, places=2)
        self.assertAlmostEqual(phys.bots[TEAM_B].np.getX(), 0.92, places=2)

        # 4. Mid-match repair timeout restores integrity, deducts -1 pt/10s, and resets BOTH bots + ball
        ref.phase = MatchReferee.PHASE_PLAYING
        phys.bots[TEAM_A].reset_pose(Point3(0.5, 0.4, 0.035), 10.0)
        phys.ball_np.setPos(0.9, -0.3, 0.04)
        phys.bots[TEAM_B].integrity = phys.bots[TEAM_B].max_integrity * 0.4
        phys.bots[TEAM_B].battery_pct = 30.0
        self.assertTrue(ref.start_repair_timeout(TEAM_B, phys))
        # Simulate 3.0 real seconds -> 20 simulated seconds -> -2 pts penalty
        for _ in range(30):
            ref.update(0.1, phys, None)
        self.assertGreater(phys.bots[TEAM_B].integrity_pct(), 60.0)
        self.assertGreaterEqual(ref.teams[TEAM_B].repair_penalty_pts, 2)
        ref.finish_repair_timeout(phys)
        self.assertEqual(ref.phase, MatchReferee.PHASE_COUNTDOWN)
        self.assertAlmostEqual(phys.ball_np.getX(), 0.0, places=2)
        self.assertAlmostEqual(phys.bots[TEAM_A].np.getX(), -0.92, places=2)
        self.assertAlmostEqual(phys.bots[TEAM_B].np.getX(), 0.92, places=2)

        # 5. Reckless rear-hit permanent damage triggers DQ
        ref.phase = MatchReferee.PHASE_PLAYING
        ref.update(0.05, phys, CollisionReport(rear_foul_offender=TEAM_A, rear_foul_reckless_dq=True))
        self.assertEqual(ref.phase, MatchReferee.PHASE_FINISHED)
        self.assertTrue(ref.teams[TEAM_A].disqualified)
        self.assertEqual(ref.winner_team, TEAM_B)
        phys.cleanup()

    def test_ai_and_replay_and_controls(self) -> None:
        # Controls mixer sanity
        l, r = mix_rc_to_tracks(1.0, 0.0)
        self.assertAlmostEqual(l, 1.0)
        self.assertAlmostEqual(r, 1.0)
        l, r = mix_rc_to_tracks(0.0, 1.0)  # Spin left CCW -> right forward, left reverse
        self.assertLess(l, 0.0)
        self.assertGreater(r, 0.0)

        # All 3 difficulties x 3 playstyles produce valid bounded motor tracks
        root = NodePath("ai_test")
        phys = RoboSoccerPhysics(root, BotConfig(), BotConfig())
        for diff in AI_DIFFICULTIES:
            for style in AI_PLAYSTYLES:
                ai = SoccerBotAI(TEAM_B, difficulty=diff, playstyle=style)
                cl, cr = ai.compute_tracks(
                    phys.bots[TEAM_B],
                    phys.bots[TEAM_A],
                    phys.ball_np.getPos(),
                    Vec3(0.2, -0.1, 0.0),
                    1.0 / 60.0,
                )
                self.assertTrue(-1.0 <= cl <= 1.0 and -1.0 <= cr <= 1.0)

        # Replay buffer records & plays back frames including wheel spin angles
        rec = GoalReplayRecorder()
        for i in range(30):
            rec.record(
                1.0 / 60.0,
                phys.bots[TEAM_A].np,
                phys.bots[TEAM_B].np,
                phys.ball_np,
                wheel_spins=(i * 0.4, i * 0.4, -i * 0.2, -i * 0.2),
            )
        self.assertTrue(rec.start_playback())
        f0 = rec.step_playback(1.0 / 60.0)
        f1 = rec.step_playback(0.25)
        self.assertIsNotNone(f0)
        self.assertIsNotNone(f1)
        self.assertGreater(f1.spin_al, f0.spin_al, "Replay must animate recorded wheel spin angles")

        # Verify goal celebration & replay can both be skipped immediately back to kickoff
        ref = MatchReferee("A", "B", freeplay=False, enable_warmup=False, enable_replay=True)
        ref.phase = MatchReferee.PHASE_GOAL_CELEBRATION
        ref.finish_goal_replay(phys)
        self.assertEqual(ref.phase, MatchReferee.PHASE_COUNTDOWN)
        ref.phase = MatchReferee.PHASE_GOAL_REPLAY
        ref.finish_goal_replay(phys)
        self.assertEqual(ref.phase, MatchReferee.PHASE_COUNTDOWN)
        phys.cleanup()

    def test_low_flat_wedge_level_no_jump_and_inward_pocket(self) -> None:
        """Verify Low Flat Wedge sits level, does not jump over opponents, and carries ball in inward pocket."""
        root = NodePath("wedge_level_test")
        wedge_cfg = BotConfig(
            bracket_shape="wedge",
            bracket_length_cm=18.5,
            bracket_depth_cm=5.5,
            bracket_height_cm=6.2,
            bracket_clearance_cm=0.3,
            pocket_depth_cm=4.2,
            weight_kg=2.6,
            voltage_v=22.0,
        )
        ok, errs = wedge_cfg.validate()
        self.assertTrue(ok, f"Custom wedge config should be valid: {errs}")
        opp_cfg = BotConfig(bracket_shape="u_cradle", weight_kg=2.4, voltage_v=20.0)
        phys = RoboSoccerPhysics(root, wedge_cfg, opp_cfg)

        # 1. Static settle: bot must sit dead-level (up.z > 0.99, no nose-up tilt)
        for _ in range(40):
            phys.step(1.0 / 60.0, ((0.0, 0.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
        self.assertGreater(phys.bots[TEAM_A].up_vec().z, 0.99, "Wedge bot must sit flat on floor")
        self.assertLess(abs(phys.bots[TEAM_A].forward_vec().z), 0.03, "Wedge bot must not pitch nose-up")

        # 2. Full-speed head-on clash: wedge bot must NOT jump over opponent (max Z stays low!)
        phys.ball_np.setPos(0.0, 0.72, 0.04)
        phys.bots[TEAM_A].reset_pose(Point3(-0.60, 0.0, 0.035), 0.0)
        phys.bots[TEAM_B].reset_pose(Point3(0.60, 0.0, 0.035), 180.0)
        max_z = 0.0
        for _ in range(110):
            phys.step(1.0 / 60.0, ((1.0, 1.0), (1.0, 1.0)), drain_battery=False, apply_damage=False)
            max_z = max(max_z, phys.bots[TEAM_A].np.getZ(), phys.bots[TEAM_B].np.getZ())
        self.assertLess(max_z, 0.075, f"Bots should stay planted instead of jumping over each other (max_z={max_z:.3f})")

        # 3. Inward pocket ball control: wedge pushes center ball straight into +X goal
        phys.reset_kickoff()
        phys.bots[TEAM_B].reset_pose(Point3(0.5, 0.72, 0.035), 180.0)
        scored = None
        for _ in range(260):
            rep = phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
            if rep.goal_scored_by is not None:
                scored = rep.goal_scored_by
                break
        self.assertEqual(scored, TEAM_A, "Low Flat Wedge with inward ball pocket should carry & score cleanly")
        phys.cleanup()

    def test_gamepad_modes_and_controller_detection(self) -> None:
        # 1. Dual-Stick RC (Type 1): Left Y = throttle, Right X = steer
        l, r = compute_gamepad_tracks(lx=0.0, ly=1.0, rx=0.0, ry=0.0, gamepad_mode="dual_rc")
        self.assertAlmostEqual(l, 1.0)
        self.assertAlmostEqual(r, 1.0)
        # Right stick pushed right (+X) -> clockwise turn (left wheel forward, right wheel reverse)
        l, r = compute_gamepad_tracks(lx=0.0, ly=0.0, rx=1.0, ry=0.0, gamepad_mode="dual_rc")
        self.assertGreater(l, 0.0)
        self.assertLess(r, 0.0)
        # Left stick X ignored in dual_rc
        l, r = compute_gamepad_tracks(lx=1.0, ly=0.0, rx=0.0, ry=0.0, gamepad_mode="dual_rc")
        self.assertEqual((l, r), (0.0, 0.0))

        # 2. Single Right Stick (Type 2): Right Y = throttle, Right X = steer
        l, r = compute_gamepad_tracks(lx=0.9, ly=0.9, rx=0.0, ry=1.0, gamepad_mode="right_stick")
        self.assertAlmostEqual(l, 1.0)
        self.assertAlmostEqual(r, 1.0)
        l, r = compute_gamepad_tracks(lx=0.0, ly=0.0, rx=-1.0, ry=0.0, gamepad_mode="right_stick")
        self.assertLess(l, 0.0)
        self.assertGreater(r, 0.0)

        # 3. Tank-Drive (Type 3): Left Y = left tracks, Right Y = right tracks
        l, r = compute_gamepad_tracks(lx=0.0, ly=0.8, rx=0.0, ry=-0.6, gamepad_mode="tank")
        self.assertAlmostEqual(l, 0.8)
        self.assertAlmostEqual(r, -0.6)

        # 4. Deadzone zeros tiny stick drift
        self.assertEqual(compute_gamepad_tracks(0.05, 0.08, -0.09, 0.10, "dual_rc"), (0.0, 0.0))

        # 5. Xbox vs PlayStation auto-detection & glyph labels
        self.assertEqual(detect_controller_family("Sony DualSense Wireless Controller"), "playstation")
        self.assertEqual(detect_controller_family("Wireless Controller"), "playstation")
        self.assertEqual(detect_controller_family("Xbox Wireless Controller"), "xbox")
        self.assertEqual(PROMPT_GLYPHS["xbox"]["reset"], "X")
        self.assertEqual(PROMPT_GLYPHS["playstation"]["reset"], "Square")
        self.assertEqual(PROMPT_GLYPHS["xbox"]["repair"], "Y")
        self.assertEqual(PROMPT_GLYPHS["playstation"]["repair"], "Triangle")
        self.assertEqual(PROMPT_GLYPHS["xbox"]["back"], "B")
        self.assertEqual(PROMPT_GLYPHS["playstation"]["back"], "Circle")
        self.assertEqual(PROMPT_GLYPHS["xbox"]["confirm"], "A")
        self.assertEqual(PROMPT_GLYPHS["playstation"]["confirm"], "Cross")
        self.assertEqual(PROMPT_GLYPHS["playstation"]["pause"], "Options")

    def test_materials_wall_sliding_ball_spin_fx_and_quick_rules(self) -> None:
        # 1. Material stats comparison (Steel > Aluminum > Acrylic armor; Aluminum slickest wall glide)
        st = BotConfig(material="steel").derived_performance()
        al = BotConfig(material="aluminum").derived_performance()
        ac = BotConfig(material="acrylic").derived_performance()
        self.assertGreater(st["max_integrity"], al["max_integrity"])
        self.assertGreater(al["max_integrity"], ac["max_integrity"])
        self.assertLess(al["wall_friction"], st["wall_friction"])
        self.assertLess(st["wall_friction"], ac["wall_friction"])
        self.assertEqual(ac["is_metal"], 0.0)

        # 2. Metal-on-Wood glancing wall slide: driving at ~38 deg into North wall slides smoothly along +X!
        root = NodePath("wall_slide_test")
        phys = RoboSoccerPhysics(root, BotConfig(material="aluminum", voltage_v=22.0), BotConfig(material="steel"))
        phys.ball_np.setPos(0.0, -0.65, 0.04)
        phys.bots[TEAM_B].reset_pose(Point3(0.9, -0.65, 0.035), 180.0)
        phys.bots[TEAM_A].reset_pose(Point3(-0.75, 0.55, 0.035), 38.0)  # Aimed obliquely into +Y wall

        max_slide = 0.0
        for _ in range(95):
            rep = phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
            max_slide = max(max_slide, rep.wall_slide_speeds[TEAM_A])
        self.assertGreater(max_slide, 0.45, f"Aluminum bot should glide smoothly along wooden wall (max_slide={max_slide:.2f})")
        self.assertGreater(phys.bots[TEAM_A].np.getX(), 0.0, "Glancing wall contact should slide forward along wall, not stop dead")

        # 3. Off-center bot-ball strike imparts Z-axis side-spin (English)
        phys.reset_kickoff()
        phys.bots[TEAM_B].reset_pose(Point3(0.9, 0.65, 0.035), 180.0)
        phys.bots[TEAM_A].reset_pose(Point3(-0.45, -0.045, 0.035), 0.0)  # Slightly off-center to clip ball edge
        max_spin_z = 0.0
        for _ in range(55):
            phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
            max_spin_z = max(max_spin_z, abs(phys.ball_body.getAngularVelocity().z))
        self.assertGreater(max_spin_z, 1.0, f"Off-center ball hit should impart spin (max_spin_z={max_spin_z:.2f})")

        # 4. Quick-Select Match Rules: custom half length & Arcade Fouls OFF
        ref = MatchReferee("A", "B", freeplay=False, enable_warmup=False, half_duration_sec=60.0, enable_fouls=False)
        self.assertAlmostEqual(ref.clock_sec, 60.0)
        ref.phase = MatchReferee.PHASE_PLAYING
        ref.update(0.05, phys, CollisionReport(rear_foul_offender=TEAM_A, rear_foul_reckless_dq=True))
        self.assertEqual(ref.teams[TEAM_A].fouls, 0)
        self.assertFalse(ref.teams[TEAM_A].disqualified)
        self.assertEqual(ref.phase, MatchReferee.PHASE_PLAYING)

        # 5. CollisionFXManager sparks & tire dust lifecycle
        fx = CollisionFXManager(root)
        fx.spawn_sparks(Point3(0, 0, 0.05), intensity=1.4, both_metal=True)
        fx.maybe_spawn_tire_dust(0, Point3(0, 0, 0.02), Vec3(1.0, 0.5, 0.0), intensity=0.8)
        self.assertGreater(len(fx.particles), 5)
        for _ in range(45):
            fx.update(0.02)
        self.assertEqual(len(fx.particles), 0, "Expired particles must clean up automatically")
        fx.cleanup()
        phys.cleanup()

    def test_compact_bot_and_low_fps_angular_stability_and_repair_guard(self) -> None:
        """Compact extreme-min bots and low-FPS steps stay planted with zero angular oscillation."""
        root = NodePath("stability_test")
        profiles = [
            BotConfig(
                bracket_shape=shape,
                chassis_length_cm=12.0,
                chassis_width_cm=14.0,
                chassis_height_cm=6.5,
                wheel_diameter_cm=4.5,
                weight_kg=1.2,
                voltage_v=12.0,
            ).clamped()
            for shape in ("wedge", "u_cradle", "v_scoop", "bumper")
        ]
        profiles.append(
            BotConfig(
                bracket_shape="bumper",
                chassis_length_cm=12.0,
                chassis_width_cm=14.0,
                chassis_height_cm=6.5,
                wheel_diameter_cm=8.5,
                bracket_height_cm=14.0,
                weight_kg=1.2,
                voltage_v=24.0,
            ).clamped()
        )
        for dt in (1.0 / 60.0, 1.0 / 20.0):
            for cfg in profiles:
                phys = RoboSoccerPhysics(root, cfg, BotConfig())
                phys.ball_np.setPos(0.0, -0.7, 0.04)
                phys.bots[TEAM_B].reset_pose(Point3(0.95, -0.7, 0.035), 180.0)
                start_x = phys.bots[TEAM_A].np.getX()
                for _ in range(35):
                    phys.step(dt, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
                    up_z = phys.bots[TEAM_A].up_vec().z
                    z_pos = phys.bots[TEAM_A].np.getZ()
                    self.assertGreater(up_z, 0.90, f"Bot tipped ({cfg.bracket_shape}, dt={dt}, up_z={up_z:.3f})")
                    self.assertLess(z_pos, 0.16, f"Bot launched ({cfg.bracket_shape}, dt={dt}, z={z_pos:.3f})")
                self.assertGreater(phys.bots[TEAM_A].np.getX(), start_x + 0.3)
                phys.cleanup()

        # Repair timeout refuses zero-damage full-battery calls (prevents free kickoff reset exploit)
        phys = RoboSoccerPhysics(root, BotConfig(), BotConfig())
        ref = MatchReferee("A", "B", freeplay=False, enable_warmup=False)
        ref.phase = MatchReferee.PHASE_PLAYING
        self.assertFalse(ref.start_repair_timeout(TEAM_A, phys))
        self.assertEqual(ref.phase, MatchReferee.PHASE_PLAYING)
        phys.bots[TEAM_A].integrity = max(0.0, phys.bots[TEAM_A].integrity - 15.0)
        self.assertTrue(ref.start_repair_timeout(TEAM_A, phys))
        self.assertEqual(ref.phase, MatchReferee.PHASE_REPAIR)
        phys.cleanup()

    def test_smooth_replay_interpolation_corner_physics_freeplay_and_preset_schema(self) -> None:
        """Regression tests for smooth replay interpolation, 90-deg corner handling, freeplay resets, and presets."""
        import json

        # 1. All bundled preset JSONs include explicit bracket_gap_cm and pass rulebook validation
        presets_dir = Path(__file__).resolve().parent.parent / "presets"
        preset_files = sorted(presets_dir.glob("*.json"))
        self.assertGreaterEqual(len(preset_files), 4)
        for pf in preset_files:
            data = json.loads(pf.read_text(encoding="utf-8"))
            self.assertIn("bracket_gap_cm", data, f"{pf.name} must explicitly declare bracket_gap_cm")
            ok, errs = BotConfig.from_dict(data).validate()
            self.assertTrue(ok, f"Preset {pf.name} failed validation: {errs}")

        # 2. Slow-motion replay interpolates smoothly between keyframes (unique poses at 60Hz playback)
        root = NodePath("reg_test")
        phys = RoboSoccerPhysics(root, BotConfig(), BotConfig())
        rec = GoalReplayRecorder()
        for i in range(25):
            phys.bots[TEAM_A].reset_pose(Point3(-0.6 + i * 0.04, 0.0, 0.035), i * 3.0)
            phys.ball_np.setPos(-0.2 + i * 0.05, 0.0, 0.04)
            rec.record(
                1.0 / 30.0,
                phys.bots[TEAM_A].np,
                phys.bots[TEAM_B].np,
                phys.ball_np,
                wheel_spins=(i * 0.5, i * 0.5, 0.0, 0.0),
            )
        self.assertTrue(rec.start_playback())
        ball_xs = []
        for _ in range(15):
            fr = rec.step_playback(1.0 / 60.0)
            self.assertIsNotNone(fr)
            ball_xs.append(round(fr.ball_pos.x, 5))
        self.assertEqual(len(set(ball_xs)), len(ball_xs), "Slow-mo replay must smoothly interpolate every frame")

        # 3. Freeplay deadlock/tangle/flip resets keep PHASE_PLAYING and clear flip_timers
        fp_ref = MatchReferee("A", "B", freeplay=True, enable_warmup=False, enable_replay=False)
        fp_ref.phase = MatchReferee.PHASE_PLAYING
        fp_ref.flip_timers = [1.5, 0.8]
        for _ in range(72):
            fp_ref.update(0.1, phys, CollisionReport(both_pushing_ball=True))
        self.assertEqual(fp_ref.phase, MatchReferee.PHASE_PLAYING, "Freeplay deadlock reset must stay in PHASE_PLAYING")

        # 4. Corner contact stability: bot driving into 90-degree corner stays upright and inside arena bounds
        phys.bots[TEAM_B].reset_pose(Point3(-0.9, -0.6, 0.035), 0.0)
        phys.bots[TEAM_A].reset_pose(Point3(ARENA_HALF_L - 0.16, 0.72, 0.035), 45.0)
        phys.ball_np.setPos(ARENA_HALF_L - 0.05, 0.84, 0.04)
        for _ in range(60):
            phys.step(1.0 / 30.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
            self.assertGreater(phys.bots[TEAM_A].up_vec().z, 0.75, "Bot must stay upright in 90-degree corner")
            bp = phys.ball_np.getPos()
            self.assertLess(abs(bp.x), ARENA_HALF_L + 0.45)
            self.assertLess(abs(bp.y), 1.25)
        phys.cleanup()

        # 5. InputManager must NOT overwrite ShowBase's "window-event" handler (window X close must exit!)
        from soccerbot.controls import InputManager

        class _FakeBase:
            def __init__(self) -> None:
                self.accepted = {}

            def accept(self, ev, fn, extraArgs=None) -> None:
                self.accepted[ev] = fn

            def devices(self):
                return None

        fake_base = _FakeBase()
        fake_base.devices = None
        mgr = InputManager(fake_base)
        self.assertNotIn(
            "window-event",
            fake_base.accepted,
            "InputManager must listen on its own DirectObject so ShowBase.windowEvent (close X) stays intact",
        )
        mgr._win_listener.ignoreAll()

        # 6. Goalpost Eye-Level near-wall cutaway group & through-wall ball locator ring
        from soccerbot.geometry import build_arena_visuals, build_ball_xray_ring

        vis_root = NodePath("near_wall_vis_test")
        arena_vis = build_arena_visuals(vis_root, {})
        self.assertFalse(arena_vis.find("**/west_near_wall_fade").isEmpty())
        ring = build_ball_xray_ring(vis_root)
        self.assertTrue(ring.isHidden())
        vis_root.removeNode()

        # 7. Goal scored callout uses scoring bot's paint color
        col_phys = RoboSoccerPhysics(
            root,
            BotConfig(name="BlueBot", color_name="Cobalt Blue"),
            BotConfig(name="RedBot", color_name="Crimson Red"),
        )
        col_ref = MatchReferee("BlueBot", "RedBot", freeplay=False, enable_warmup=False, enable_replay=False)
        col_ref.phase = MatchReferee.PHASE_PLAYING
        col_ref.update(0.05, col_phys, CollisionReport(goal_scored_by=TEAM_A))
        r, g, b, _ = col_ref.callout_color
        self.assertGreater(b, r)
        self.assertGreater(b, g)
        col_ref.phase = MatchReferee.PHASE_PLAYING
        col_ref.update(0.05, col_phys, CollisionReport(goal_scored_by=TEAM_B))
        r2, g2, b2, _ = col_ref.callout_color
        self.assertGreater(r2, g2)
        self.assertGreater(r2, b2)
        col_phys.cleanup()

    def test_wedge_lifting_and_clearance_duel(self) -> None:
        """Lower front wedge scoops under a higher bot, cutting its traction without jumping over it."""
        root = NodePath("wedge_duel_test")
        low_wedge = BotConfig(
            name="LowWedge",
            bracket_shape="wedge",
            bracket_clearance_cm=0.4,
            weight_kg=2.2,
            voltage_v=20.0,
        )
        high_bumper = BotConfig(
            name="HighBumper",
            bracket_shape="bumper",
            bracket_clearance_cm=2.2,
            weight_kg=2.8,
            voltage_v=20.0,
        )
        phys = RoboSoccerPhysics(root, low_wedge, high_bumper)
        phys.ball_np.setPos(0.0, 0.75, 0.04)
        phys.bots[TEAM_A].reset_pose(Point3(-0.35, 0.0, 0.035), 0.0)
        phys.bots[TEAM_B].reset_pose(Point3(0.35, 0.0, 0.035), 180.0)

        max_lift_b = 0.0
        min_traction_b = 1.0
        max_z = 0.0
        saw_lift_event = False
        for _ in range(120):
            rep = phys.step(1.0 / 60.0, ((1.0, 1.0), (1.0, 1.0)), drain_battery=False, apply_damage=False)
            max_lift_b = max(max_lift_b, phys.bots[TEAM_B].lift_fraction)
            min_traction_b = min(min_traction_b, phys.bots[TEAM_B].traction_scale)
            max_z = max(max_z, phys.bots[TEAM_A].np.getZ(), phys.bots[TEAM_B].np.getZ())
            if rep.wedge_lift_victim == TEAM_B:
                saw_lift_event = True

        self.assertTrue(saw_lift_event, "Low wedge must register a wedge-lift event against higher bumper")
        self.assertGreater(max_lift_b, 0.35, f"Higher bumper should be lifted (max_lift_b={max_lift_b:.2f})")
        self.assertLess(min_traction_b, 0.70, f"Lifted bot should lose traction (min_traction_b={min_traction_b:.2f})")
        self.assertGreater(
            phys.bots[TEAM_B].np.getX(),
            0.22,
            f"Lighter low wedge should push heavier lifted bumper back (x={phys.bots[TEAM_B].np.getX():.3f})",
        )
        self.assertLess(max_z, 0.075, f"Wedge duel must tilt/scoop without jumping over (max_z={max_z:.3f})")

        # Floor-seam scrape tradeoff: ultra-low 0.3 cm wedge scrapes at x=0 seam, 1.0 cm glides cleanly
        phys.bots[TEAM_A].rebuild(BotConfig(bracket_shape="wedge", bracket_clearance_cm=0.3, voltage_v=22.0))
        phys.bots[TEAM_B].reset_pose(Point3(0.9, 0.72, 0.035), 180.0)
        phys.bots[TEAM_A].reset_pose(Point3(-0.55, 0.0, 0.035), 0.0)
        scraped_low = False
        for _ in range(70):
            phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
            if phys.bots[TEAM_A].floor_scrape_active:
                scraped_low = True
        self.assertTrue(scraped_low, "Ultra-low 0.3 cm clearance should catch/scrape at floor seams at speed")

        phys.bots[TEAM_A].rebuild(BotConfig(bracket_shape="wedge", bracket_clearance_cm=1.0, voltage_v=22.0))
        phys.bots[TEAM_A].reset_pose(Point3(-0.55, 0.0, 0.035), 0.0)
        scraped_norm = False
        for _ in range(70):
            phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
            if phys.bots[TEAM_A].floor_scrape_active:
                scraped_norm = True
        self.assertFalse(scraped_norm, "Normal 1.0 cm clearance should glide cleanly over floor seams")
        phys.cleanup()

    def test_motor_stall_thermals_and_esc_spool(self) -> None:
        """Stalled pushing heats motors, sags voltage, drains battery faster, and cools on rest/service."""
        root = NodePath("thermal_test")
        phys = RoboSoccerPhysics(
            root,
            BotConfig(voltage_v=24.0, weight_kg=2.5, bracket_shape="bumper"),
            BotConfig(voltage_v=24.0, weight_kg=2.5, bracket_shape="bumper"),
        )
        phys.ball_np.setPos(0.0, 0.75, 0.04)

        # 1. ESC spool: 1 frame of full throttle does not teleport eff_cmd to 1.0 instantaneously
        phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
        self.assertGreater(phys.bots[TEAM_A].eff_cmd_l, 0.1)
        self.assertLess(phys.bots[TEAM_A].eff_cmd_l, 0.9)

        # 2. Nose-to-nose stall lock for 4.5s heats motors & deepens voltage sag vs normal driving
        phys.bots[TEAM_A].reset_pose(Point3(-0.14, 0.0, 0.035), 0.0)
        phys.bots[TEAM_B].reset_pose(Point3(0.14, 0.0, 0.035), 180.0)
        min_v_stall = 99.0
        for _ in range(270):
            phys.step(1.0 / 60.0, ((1.0, 1.0), (1.0, 1.0)), drain_battery=True, apply_damage=False)
            min_v_stall = min(min_v_stall, phys.bots[TEAM_A].live_voltage)
        hot_temp = phys.bots[TEAM_A].motor_temp_c
        self.assertGreater(phys.bots[TEAM_A].stall_factor, 0.45, "Locked pushing must raise stall_factor")
        self.assertGreater(hot_temp, 65.0, f"Prolonged stall must heat motors (temp={hot_temp:.1f}C)")
        self.assertLess(min_v_stall, 21.5, f"Stall current must cause LiPo voltage sag (min_v={min_v_stall:.2f}V)")

        # 3. Coasting cools motors down, and full_service resets temp to ambient
        for _ in range(120):
            phys.step(1.0 / 60.0, ((0.0, 0.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
        self.assertLess(phys.bots[TEAM_A].motor_temp_c, hot_temp - 5.0, "Coasting must cool hot motors")
        phys.bots[TEAM_A].full_service()
        self.assertAlmostEqual(phys.bots[TEAM_A].motor_temp_c, 28.0, places=1)
        phys.cleanup()

    def test_weight_transfer_cog_roll_and_tire_slip(self) -> None:
        """Hard accel/brake shifts effective clearance, tall builds roll more than wide ones, and hard turns trigger slip."""
        root = NodePath("wt_cog_test")
        tall_cfg = BotConfig(
            chassis_height_cm=19.0,
            chassis_width_cm=14.5,
            chassis_length_cm=17.0,
            voltage_v=24.0,
            tire_grip=0.65,
            bracket_clearance_cm=1.0,
        )
        wide_cfg = BotConfig(
            chassis_height_cm=7.5,
            chassis_width_cm=24.0,
            chassis_length_cm=18.5,
            voltage_v=24.0,
            tire_grip=0.65,
            bracket_clearance_cm=1.0,
        )
        phys = RoboSoccerPhysics(root, tall_cfg, wide_cfg)
        phys.ball_np.setPos(0.0, 0.75, 0.04)
        phys.bots[TEAM_A].reset_pose(Point3(-0.85, -0.30, 0.035), 0.0)
        phys.bots[TEAM_B].reset_pose(Point3(-0.85, 0.30, 0.035), 0.0)

        # 1. Hard acceleration raises effective clearance (rear squat), hard reverse braking lowers it (nose dive)
        for _ in range(18):
            phys.step(1.0 / 60.0, ((1.0, 1.0), (1.0, 1.0)), drain_battery=False, apply_damage=False)
        accel_clear = phys.bots[TEAM_A].effective_clearance_cm()
        for _ in range(18):
            phys.step(1.0 / 60.0, ((-1.0, -1.0), (-1.0, -1.0)), drain_battery=False, apply_damage=False)
        brake_clear = phys.bots[TEAM_A].effective_clearance_cm()
        self.assertGreater(
            accel_clear,
            brake_clear + 0.05,
            f"Hard accel should squat rear (+clearance) vs hard brake nose dive (accel={accel_clear:.2f}, brake={brake_clear:.2f})",
        )

        # 2. High-speed sharp turn: tall narrow bot leans more than wide low bot & breaks into tire slip
        phys.bots[TEAM_A].reset_pose(Point3(-0.85, -0.35, 0.035), 0.0)
        phys.bots[TEAM_B].reset_pose(Point3(-0.85, 0.35, 0.035), 0.0)
        for _ in range(30):
            phys.step(1.0 / 60.0, ((1.0, 1.0), (1.0, 1.0)), drain_battery=False, apply_damage=False)
        max_tilt_tall = 0.0
        max_tilt_wide = 0.0
        saw_slip = False
        for _ in range(35):
            phys.step(1.0 / 60.0, ((-0.4, 1.0), (-0.4, 1.0)), drain_battery=False, apply_damage=False)
            max_tilt_tall = max(max_tilt_tall, 1.0 - phys.bots[TEAM_A].up_vec().z)
            max_tilt_wide = max(max_tilt_wide, 1.0 - phys.bots[TEAM_B].up_vec().z)
            if phys.bots[TEAM_A].tire_slip_active or phys.bots[TEAM_B].tire_slip_active:
                saw_slip = True
        self.assertGreater(
            max_tilt_tall,
            max_tilt_wide,
            f"Tall narrow bot should lean more in hard turns than wide low bot (tall={max_tilt_tall:.5f}, wide={max_tilt_wide:.5f})",
        )
        self.assertTrue(saw_slip, "Hard high-speed turn on 0.65 grip tires should enter kinetic slip regime")
        phys.cleanup()

    def test_pinch_shots_wedge_loft_and_soft_goal_net(self) -> None:
        """Verify bot-wall pinch shots, wedge ball loft/backspin, and soft goal-net energy absorption."""
        root = NodePath("ball_phys_test")
        phys = RoboSoccerPhysics(
            root,
            BotConfig(bracket_shape="wedge", voltage_v=24.0, weight_kg=2.5),
            BotConfig(bracket_shape="bumper", voltage_v=20.0, weight_kg=2.5),
        )

        # 1. Fast wedge strike chips the ball slightly airborne (loft) without launching out of bounds
        phys.bots[TEAM_B].reset_pose(Point3(0.9, 0.72, 0.035), 180.0)
        phys.bots[TEAM_A].reset_pose(Point3(-0.75, 0.0, 0.035), 0.0)
        phys.ball_np.setPos(0.0, 0.0, 0.038)
        phys.ball_body.setLinearVelocity(Vec3(0, 0, 0))
        max_ball_z = 0.0
        for _ in range(70):
            phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
            max_ball_z = max(max_ball_z, phys.ball_np.getZ())
        self.assertGreater(max_ball_z, 0.045, f"Fast wedge strike should subtly loft the ball (max_z={max_ball_z:.4f})")
        self.assertLess(max_ball_z, 0.25, f"Ball loft must stay controlled & low (max_z={max_ball_z:.4f})")

        # 2. Bot-Wall pinch shot: squeezing ball into North (+Y) wall at an oblique angle pops it rapidly along +X
        phys.bots[TEAM_A].reset_pose(Point3(-0.35, 0.56, 0.035), 35.0)
        phys.ball_np.setPos(-0.02, 0.87, 0.038)
        phys.ball_body.setLinearVelocity(Vec3(0, 0, 0))
        max_pinch = 0.0
        for _ in range(55):
            rep = phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
            max_pinch = max(max_pinch, rep.pinch_shot_speed)
        self.assertGreater(max_pinch, 1.5, f"Oblique bot-wall squeeze should trigger a pinch shot (max_pinch={max_pinch:.2f})")

        # 3. Soft goal-net absorption: fast ball fired into East (+X) goal settles inside instead of bouncing back out
        phys.bots[TEAM_A].reset_pose(Point3(-0.8, 0.5, 0.035), 0.0)
        phys.ball_np.setPos(ARENA_HALF_L + 0.04, 0.0, 0.04)
        phys.ball_body.setLinearVelocity(Vec3(3.2, 0.0, 0.0))
        for _ in range(45):
            phys.step(1.0 / 60.0, ((0.0, 0.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
        self.assertGreater(
            phys.ball_np.getX(),
            ARENA_HALF_L + 0.02,
            f"Soft goal net must absorb fast shot instead of bouncing it back out (x={phys.ball_np.getX():.3f})",
        )
        self.assertLess(phys.ball_body.getLinearVelocity().length(), 0.45, "Ball should settle gently in goal net")
        phys.cleanup()

    def test_localized_drivetrain_bracket_damage_and_repair(self) -> None:
        """Side hits weaken that side's drivetrain (pulling steering), front hits bend bracket, repair restores all."""
        root = NodePath("local_dmg_test")
        phys = RoboSoccerPhysics(root, BotConfig(bracket_shape="wedge", bracket_clearance_cm=0.6), BotConfig())
        bot = phys.bots[TEAM_A]
        bot.reset_pose(Point3(0.0, 0.0, 0.035), 0.0)  # Facing +X, so +Y is left, -Y is right

        # 1. Left-flank hit weakens left_drive_hp -> driving straight forward pulls left (+Y / CCW yaw)
        base_clear = bot.effective_clearance_cm()
        bot.apply_localized_damage(Point3(0.0, 0.09, 0.04), dmg_amount=22.0, impact_speed=2.4)
        self.assertLess(bot.left_drive_hp, 0.85)
        self.assertAlmostEqual(bot.right_drive_hp, 1.0, places=3)
        self.assertGreater(bot.shock_glitch_timer, 0.05, "Extreme shock >2.05 m/s should trigger brief ESC stutter")

        # Drive straight forward after glitch clears -> weaker left drive causes CCW (+Y) pull
        phys.bots[TEAM_B].reset_pose(Point3(0.9, -0.7, 0.035), 180.0)
        phys.ball_np.setPos(0.0, -0.7, 0.04)
        for _ in range(45):
            phys.step(1.0 / 60.0, ((1.0, 1.0), (0.0, 0.0)), drain_battery=False, apply_damage=False)
        self.assertGreater(bot.np.getY(), 0.02, f"Damaged left drivetrain should pull left (+Y), got y={bot.np.getY():.3f}")

        # 2. Heavy front nose hit bends bracket & raises effective ground clearance
        bot.reset_pose(Point3(0.0, 0.0, 0.035), 0.0)
        bot.apply_localized_damage(Point3(0.11, 0.0, 0.04), dmg_amount=25.0, impact_speed=1.8)
        self.assertGreater(bot.bracket_bend_cm, 0.20)
        self.assertGreater(bot.effective_clearance_cm(), base_clear + 0.20)

        # 3. Full service / repair restores localized drivetrain, bracket bend, & thermals
        bot.full_service()
        self.assertAlmostEqual(bot.left_drive_hp, 1.0, places=3)
        self.assertAlmostEqual(bot.right_drive_hp, 1.0, places=3)
        self.assertAlmostEqual(bot.bracket_bend_cm, 0.0, places=3)
        self.assertAlmostEqual(bot.shock_glitch_timer, 0.0, places=3)
        phys.cleanup()


if __name__ == "__main__":
    unittest.main()
