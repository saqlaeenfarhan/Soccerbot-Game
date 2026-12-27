"""Robo Soccer Match & Referee State Machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .constants import (
    DEADLOCK_LIMIT_SEC,
    FREE_RESETS_PER_TEAM,
    HALF_DURATION_SEC,
    HALFTIME_DURATION_SEC,
    MAX_REPAIR_TIMEOUT_SEC,
    POINTS_PER_FOUL,
    POINTS_PER_GOAL,
    REPAIR_PENALTY_INTERVAL_SEC,
    REPAIR_SIM_SPEED_MULT,
    TANGLE_LIMIT_SEC,
    TEAM_A,
    TEAM_B,
    WARMUP_DURATION_SEC,
)
from .physics import CollisionReport, RoboSoccerPhysics


@dataclass
class TeamMatchStats:
    name: str
    score: int = 0
    goals: int = 0
    fouls: int = 0
    free_resets_left: int = FREE_RESETS_PER_TEAM
    repair_sec_used: float = 0.0
    repair_penalty_pts: int = 0
    disqualified: bool = False


class MatchReferee:
    """Enforces competition rules: halves, goals, rear-hit fouls, 7s deadlock, repair timeout, DQ."""

    PHASE_WARMUP = "WARMUP"
    PHASE_COUNTDOWN = "COUNTDOWN"
    PHASE_PLAYING = "PLAYING"
    PHASE_GOAL_CELEBRATION = "GOAL_CELEBRATION"
    PHASE_GOAL_REPLAY = "GOAL_REPLAY"
    PHASE_HALFTIME = "HALFTIME"
    PHASE_REPAIR = "REPAIR"
    PHASE_FINISHED = "FINISHED"

    def __init__(
        self,
        name_a: str,
        name_b: str,
        freeplay: bool = False,
        enable_warmup: bool = False,
        enable_replay: bool = True,
        half_duration_sec: float = HALF_DURATION_SEC,
        enable_fouls: bool = True,
    ) -> None:
        self.freeplay = freeplay
        self.enable_replay = enable_replay
        self.half_duration_sec: float = float(half_duration_sec)
        self.enable_fouls: bool = bool(enable_fouls)
        self.teams: List[TeamMatchStats] = [
            TeamMatchStats(name=name_a),
            TeamMatchStats(name=name_b),
        ]

        self.half: int = 1
        self.clock_sec: float = WARMUP_DURATION_SEC if (enable_warmup and not freeplay) else self.half_duration_sec
        self.phase: str = (
            self.PHASE_PLAYING
            if freeplay
            else (self.PHASE_WARMUP if enable_warmup else self.PHASE_COUNTDOWN)
        )
        self.phase_timer: float = 2.6 if self.phase == self.PHASE_COUNTDOWN else 0.0

        # Active referee sensors
        self.deadlock_timer: float = 0.0
        self.tangle_timer: float = 0.0
        self.flip_timers: List[float] = [0.0, 0.0]

        # Callout banner & event queue (consumed by UI/audio)
        self.callout_text: str = "PRACTICE / FREEPLAY" if freeplay else (
            "3-MIN SETUP & TEST WARM-UP (SPACE TO START)" if enable_warmup else "GET READY — KICKOFF"
        )
        self.callout_color: tuple = (0.95, 0.85, 0.25, 1.0)
        self.callout_timer: float = 3.5
        self.audio_events: List[str] = []

        # Goal replay tracking
        self.last_scorer: Optional[int] = None
        self.pending_replay_request: bool = False

        # Mid-match repair timeout state
        self.repair_team: Optional[int] = None
        self.repair_sim_elapsed: float = 0.0
        self.repair_penalties_charged: int = 0
        self.repair_start_integrity: float = 0.0
        self.repair_start_battery: float = 0.0

        # Match outcome
        self.winner_team: Optional[int] = None   # TEAM_A, TEAM_B, or None (Draw)
        self.finish_reason: str = ""

    def pop_audio_events(self) -> List[str]:
        ev = list(self.audio_events)
        self.audio_events.clear()
        return ev

    def set_callout(self, text: str, color=(0.98, 0.92, 0.30, 1.0), duration: float = 2.8) -> None:
        self.callout_text = text
        self.callout_color = color
        self.callout_timer = duration

    def skip_warmup(self, physics: RoboSoccerPhysics) -> None:
        if self.phase != self.PHASE_WARMUP:
            return
        for b in physics.bots:
            b.full_service()
        physics.reset_kickoff()
        self.half = 1
        self.clock_sec = self.half_duration_sec
        self.phase = self.PHASE_COUNTDOWN
        self.phase_timer = 2.5
        self.set_callout("WARM-UP COMPLETE — 1ST HALF KICKOFF!", (0.3, 0.95, 0.5, 1.0), 2.5)
        self.audio_events.append("whistle_short")

    def start_second_half(self, physics: RoboSoccerPhysics) -> None:
        if self.phase != self.PHASE_HALFTIME:
            return
        for b in physics.bots:
            b.full_service()
        physics.reset_kickoff()
        self.half = 2
        self.clock_sec = self.half_duration_sec
        self.phase = self.PHASE_COUNTDOWN
        self.phase_timer = 2.5
        self.deadlock_timer = 0.0
        self.tangle_timer = 0.0
        self.flip_timers = [0.0, 0.0]
        self.set_callout("2ND HALF KICKOFF — FRESH BATTERIES & FULL REPAIR!", (0.3, 0.95, 0.5, 1.0), 2.6)
        self.audio_events.append("whistle_short")

    def request_free_reset(self, team: int, physics: RoboSoccerPhysics) -> None:
        if self.phase not in (self.PHASE_PLAYING, self.PHASE_WARMUP):
            return
        physics.reset_kickoff()
        self.deadlock_timer = 0.0
        self.tangle_timer = 0.0
        self.flip_timers = [0.0, 0.0]
        if self.freeplay or self.phase == self.PHASE_WARMUP:
            self.set_callout(f"{self.teams[team].name}: FULL RESTART TO STARTING POSITIONS", (0.5, 0.85, 1.0, 1.0), 1.8)
            return

        st = self.teams[team]
        self.phase = self.PHASE_COUNTDOWN
        self.phase_timer = 1.6
        if st.free_resets_left > 0:
            st.free_resets_left -= 1
            self.set_callout(f"{st.name}: FREE RESET — RESTART FROM MARKS (0 LEFT)", (0.4, 0.88, 1.0, 1.0), 2.4)
            self.audio_events.append("whistle_short")
        elif not self.enable_fouls:
            self.set_callout(f"{st.name}: ARCADE RESET — RESTART FROM MARKS", (0.4, 0.88, 1.0, 1.0), 2.2)
            self.audio_events.append("whistle_short")
        else:
            st.fouls += 1
            st.score += POINTS_PER_FOUL
            self.set_callout(f"{st.name}: EXTRA RESET FOUL (-1 PT) — RESTART", (1.0, 0.35, 0.25, 1.0), 2.5)
            self.audio_events.append("foul_buzz")

    def start_repair_timeout(self, team: int, physics: RoboSoccerPhysics) -> bool:
        if self.phase != self.PHASE_PLAYING or self.freeplay:
            return False
        if self.teams[team].repair_sec_used >= MAX_REPAIR_TIMEOUT_SEC - 1.0:
            self.set_callout(f"{self.teams[team].name}: MAX 3-MIN REPAIR TIME EXHAUSTED!", (1.0, 0.3, 0.2, 1.0), 2.4)
            return False
        bot = physics.bots[team]
        needs_local = bot.left_drive_hp < 0.98 or bot.right_drive_hp < 0.98 or bot.bracket_bend_cm > 0.05
        if bot.integrity_pct() >= 99.5 and bot.battery_pct >= 99.0 and not needs_local:
            self.set_callout(f"{self.teams[team].name}: ALREADY AT 100% — NO REPAIR NEEDED", (0.75, 0.85, 1.0, 1.0), 2.0)
            return False
        self.phase = self.PHASE_REPAIR
        self.repair_team = team
        self.repair_sim_elapsed = 0.0
        self.repair_penalties_charged = 0
        self.repair_start_integrity = bot.integrity_pct()
        self.repair_start_battery = bot.battery_pct
        self.set_callout(f"{self.teams[team].name}: REPAIR TIMEOUT (-1 PT / 10s)", (1.0, 0.78, 0.2, 1.0), 3.0)
        self.audio_events.append("whistle_short")
        return True

    def finish_repair_timeout(self, physics: RoboSoccerPhysics) -> None:
        if self.phase != self.PHASE_REPAIR or self.repair_team is None:
            return
        team = self.repair_team
        # Charge at least 1 penalty tick if any repair time elapsed (>0.5s)
        if self.repair_sim_elapsed > 0.5 and self.repair_penalties_charged == 0:
            self._charge_repair_penalty(team)
        physics.reset_kickoff()
        self.deadlock_timer = 0.0
        self.tangle_timer = 0.0
        self.flip_timers = [0.0, 0.0]
        self.repair_team = None
        self.phase = self.PHASE_COUNTDOWN
        self.phase_timer = 1.6
        self.set_callout(f"{self.teams[team].name}: REPAIRS DONE — RESTART FROM MARKS!", (0.35, 0.95, 0.5, 1.0), 2.0)
        self.audio_events.append("whistle_short")

    def _charge_repair_penalty(self, team: int) -> None:
        self.repair_penalties_charged += 1
        self.teams[team].repair_penalty_pts += 1
        self.teams[team].score += POINTS_PER_FOUL
        self.audio_events.append("repair_tick")

    def finish_goal_replay(self, physics: RoboSoccerPhysics) -> None:
        if self.phase not in (self.PHASE_GOAL_REPLAY, self.PHASE_GOAL_CELEBRATION):
            return
        self.pending_replay_request = False
        physics.reset_kickoff()
        self.deadlock_timer = 0.0
        self.tangle_timer = 0.0
        self.flip_timers = [0.0, 0.0]
        if self.freeplay:
            self.phase = self.PHASE_PLAYING
            self.set_callout("BALL RESET — PRACTICE ON!", (0.4, 0.9, 0.6, 1.0), 1.6)
        else:
            self.phase = self.PHASE_COUNTDOWN
            self.phase_timer = 2.0
            self.set_callout("KICKOFF!", (0.98, 0.92, 0.30, 1.0), 1.6)

    def update(self, dt: float, physics: RoboSoccerPhysics, report: Optional[CollisionReport]) -> None:
        """Advance match clocks, referee rules, deadlock timers, and pit-stop repairs."""
        self.callout_timer = max(0.0, self.callout_timer - dt)

        if self.phase == self.PHASE_WARMUP:
            self.clock_sec = max(0.0, self.clock_sec - dt)
            # Reset bots & ball to starting positions if scored during warm-up
            if report and report.goal_scored_by is not None:
                physics.reset_kickoff()
                self.set_callout("WARM-UP SHOT! (PRESS SPACE TO START MATCH)", (0.45, 0.9, 1.0, 1.0), 2.0)
                self.audio_events.append("goal_horn")
            if self.clock_sec <= 0.0:
                self.skip_warmup(physics)
            return

        if self.phase == self.PHASE_COUNTDOWN:
            self.phase_timer -= dt
            if self.phase_timer <= 0.0:
                self.phase = self.PHASE_PLAYING
                self.set_callout("PLAY!", (0.25, 1.0, 0.45, 1.0), 1.2)
                self.audio_events.append("whistle_short")
            return

        if self.phase == self.PHASE_GOAL_CELEBRATION:
            self.phase_timer -= dt
            if self.phase_timer <= 0.0:
                if self.enable_replay:
                    self.phase = self.PHASE_GOAL_REPLAY
                    self.pending_replay_request = True
                else:
                    self.phase = self.PHASE_GOAL_REPLAY
                    self.finish_goal_replay(physics)
            return

        if self.phase == self.PHASE_GOAL_REPLAY:
            # Managed externally by ReplaySystem; calls finish_goal_replay when done
            return

        if self.phase == self.PHASE_HALFTIME:
            self.phase_timer = max(0.0, self.phase_timer - dt)
            if self.phase_timer <= 0.0:
                self.start_second_half(physics)
            return

        if self.phase == self.PHASE_REPAIR and self.repair_team is not None:
            team = self.repair_team
            bot = physics.bots[team]
            sim_dt = dt * REPAIR_SIM_SPEED_MULT
            remaining_budget = max(0.0, MAX_REPAIR_TIMEOUT_SEC - self.teams[team].repair_sec_used)
            sim_dt = min(sim_dt, remaining_budget)
            self.repair_sim_elapsed += sim_dt
            self.teams[team].repair_sec_used += sim_dt

            # Restore structural integrity (~1.6% per sim sec), localized subsystems, thermals, & battery
            bot.integrity = min(bot.max_integrity, bot.integrity + bot.max_integrity * 0.016 * sim_dt)
            bot.left_drive_hp = min(1.0, bot.left_drive_hp + 0.025 * sim_dt)
            bot.right_drive_hp = min(1.0, bot.right_drive_hp + 0.025 * sim_dt)
            bot.bracket_bend_cm = max(0.0, bot.bracket_bend_cm - 0.03 * sim_dt)
            bot.motor_temp_c = max(28.0, bot.motor_temp_c - 1.5 * sim_dt)
            bot.thermal_cutoff = False
            bot.battery_pct = min(100.0, bot.battery_pct + 2.2 * sim_dt)
            bot.live_voltage = bot.cfg.voltage_v

            expected_penalties = int(self.repair_sim_elapsed // REPAIR_PENALTY_INTERVAL_SEC)
            while self.repair_penalties_charged < expected_penalties:
                self._charge_repair_penalty(team)

            # Auto-resume when fully repaired + 100% battery OR 3-min limit reached
            if (bot.integrity_pct() >= 99.9 and bot.battery_pct >= 99.9) or (
                self.teams[team].repair_sec_used >= MAX_REPAIR_TIMEOUT_SEC - 0.1
            ):
                self.finish_repair_timeout(physics)
            return

        if self.phase != self.PHASE_PLAYING:
            return

        # --- ACTIVE PLAY ---
        if not self.freeplay:
            self.clock_sec = max(0.0, self.clock_sec - dt)

        if report is not None:
            # 1. Check Goal (+10 points)
            if report.goal_scored_by is not None:
                scorer = report.goal_scored_by
                self.last_scorer = scorer
                self.teams[scorer].goals += 1
                self.teams[scorer].score += POINTS_PER_GOAL
                self.deadlock_timer = 0.0
                self.tangle_timer = 0.0
                self.flip_timers = [0.0, 0.0]
                self.phase = self.PHASE_GOAL_CELEBRATION
                self.phase_timer = 1.25
                # Color the goal callout with the scoring bot's paint color (lifted for dark-banner readability)
                r, g, b = physics.bots[scorer].cfg.rgb()
                peak = max(r, g, b, 0.01)
                if peak < 0.30:
                    # Very dark finishes (e.g., Stealth Carbon) lift to crisp bright metallic silver-tint
                    goal_col = (min(1.0, r + 0.58), min(1.0, g + 0.60), min(1.0, b + 0.64), 1.0)
                else:
                    boost = max(1.0, 0.98 / peak)
                    goal_col = (
                        min(1.0, r * boost * 0.88 + 0.12),
                        min(1.0, g * boost * 0.88 + 0.12),
                        min(1.0, b * boost * 0.88 + 0.12),
                        1.0,
                    )
                self.set_callout(
                    f"GOAL!! {self.teams[scorer].name} (+{POINTS_PER_GOAL} PTS)",
                    goal_col,
                    2.6,
                )
                self.audio_events.append("goal_horn")
                return

            # 2. Check Rear-Hit Foul (-1 pt) & Reckless Permanent Damage DQ (only when fouls enabled)
            if not self.freeplay and self.enable_fouls and report.rear_foul_offender is not None:
                off = report.rear_foul_offender
                self.teams[off].fouls += 1
                self.teams[off].score += POINTS_PER_FOUL
                if report.rear_foul_reckless_dq:
                    self.teams[off].disqualified = True
                    self.winner_team = 1 - off
                    self.finish_reason = (
                        f"DISQUALIFICATION: {self.teams[off].name} permanently damaged opponent via reckless rear foul!"
                    )
                    self.phase = self.PHASE_FINISHED
                    self.set_callout(f"DISQUALIFIED! {self.teams[off].name} — RECKLESS DAMAGE", (1.0, 0.2, 0.2, 1.0), 6.0)
                    self.audio_events.append("whistle_long")
                    self.audio_events.append("foul_buzz")
                    return
                else:
                    self.set_callout(f"FOUL! {self.teams[off].name} REAR-ENDED OPPONENT (-1 PT)", (1.0, 0.35, 0.22, 1.0), 2.5)
                    self.audio_events.append("foul_buzz")

            # 3. 7-Second Deadlock Rule (Rulebook Page 8)
            if report.both_pushing_ball:
                self.deadlock_timer += dt
                if self.deadlock_timer >= DEADLOCK_LIMIT_SEC:
                    self.deadlock_timer = 0.0
                    self.tangle_timer = 0.0
                    physics.reset_kickoff()
                    if not self.freeplay:
                        self.phase = self.PHASE_COUNTDOWN
                        self.phase_timer = 1.8
                    self.set_callout("7s DEADLOCK! REFEREE WHISTLE — FULL RESET", (1.0, 0.78, 0.15, 1.0), 2.8)
                    self.audio_events.append("whistle_double")
                    return
            else:
                self.deadlock_timer = max(0.0, self.deadlock_timer - dt * 2.2)

            # 4. Tangled Bots Rule (Rulebook Page 7)
            combined_spd = physics.bots[TEAM_A].speed_mps() + physics.bots[TEAM_B].speed_mps()
            if report.bots_in_contact and combined_spd < 0.16 and not report.both_pushing_ball:
                self.tangle_timer += dt
                if self.tangle_timer >= TANGLE_LIMIT_SEC:
                    self.tangle_timer = 0.0
                    self.deadlock_timer = 0.0
                    self.flip_timers = [0.0, 0.0]
                    physics.reset_kickoff()
                    if not self.freeplay:
                        self.phase = self.PHASE_COUNTDOWN
                        self.phase_timer = 1.6
                    self.set_callout("BOTS TANGLED — REFEREE FULL RESTART", (1.0, 0.78, 0.22, 1.0), 2.6)
                    self.audio_events.append("whistle_double")
                    return
            else:
                self.tangle_timer = max(0.0, self.tangle_timer - dt * 2.5)

        # Auto-righting referee restart if a bot stays flipped upside down for > 2.8s
        for idx, bot in enumerate(physics.bots):
            if bot.is_flipped():
                self.flip_timers[idx] += dt
                if self.flip_timers[idx] > 2.8:
                    self.flip_timers = [0.0, 0.0]
                    self.deadlock_timer = 0.0
                    self.tangle_timer = 0.0
                    physics.reset_kickoff()
                    if not self.freeplay:
                        self.phase = self.PHASE_COUNTDOWN
                        self.phase_timer = 1.6
                    self.set_callout(f"{self.teams[idx].name} FLIPPED — REFEREE FULL RESTART", (0.95, 0.75, 0.25, 1.0), 2.2)
                    self.audio_events.append("whistle_short")
                    return
            else:
                self.flip_timers[idx] = 0.0

        # 5. Half-time & Full-time check
        if not self.freeplay and self.clock_sec <= 0.0:
            if self.half == 1:
                self.phase = self.PHASE_HALFTIME
                self.phase_timer = HALFTIME_DURATION_SEC
                self.deadlock_timer = 0.0
                self.tangle_timer = 0.0
                self.set_callout("HALFTIME — 1-MIN FREE MAINTENANCE & RE-TUNE!", (0.35, 0.85, 1.0, 1.0), 4.0)
                self.audio_events.append("whistle_double")
            else:
                self._conclude_match()

    def _conclude_match(self) -> None:
        self.phase = self.PHASE_FINISHED
        sa, sb = self.teams[TEAM_A].score, self.teams[TEAM_B].score
        if sa > sb:
            self.winner_team = TEAM_A
            self.finish_reason = f"{self.teams[TEAM_A].name} WINS {sa} to {sb}!"
        elif sb > sa:
            self.winner_team = TEAM_B
            self.finish_reason = f"{self.teams[TEAM_B].name} WINS {sb} to {sa}!"
        else:
            self.winner_team = None
            self.finish_reason = f"DRAW MATCH ({sa} - {sb})!"
        self.set_callout(f"FULL TIME — {self.finish_reason}", (0.3, 0.95, 0.55, 1.0), 6.0)
        self.audio_events.append("whistle_long")
