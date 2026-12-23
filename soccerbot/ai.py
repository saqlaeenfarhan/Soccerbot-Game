"""3-tier x 3-playstyle Robo Soccer AI controller obeying competition foul & battery rules."""

from __future__ import annotations

import math
from typing import Tuple

from panda3d.core import Point3, Vec3

from .constants import ARENA_HALF_L, ARENA_HALF_W, GOAL_HALF_W, TEAM_A
from .controls import mix_rc_to_tracks
from .physics import BotPhysicsState

AI_DIFFICULTIES = ("Rookie", "Competitor", "Champion")
AI_PLAYSTYLES = ("U-Cradle Striker", "Aggressive Rammer", "Defensive Blocker")


def _wrap_angle(rad: float) -> float:
    while rad > math.pi:
        rad -= 2.0 * math.pi
    while rad < -math.pi:
        rad += 2.0 * math.pi
    return rad


class SoccerBotAI:
    """Autonomous RC driver for an AI SoccerBot."""

    def __init__(
        self,
        team: int,
        difficulty: str = "Competitor",
        playstyle: str = "U-Cradle Striker",
    ) -> None:
        self.team = team
        self.difficulty = difficulty if difficulty in AI_DIFFICULTIES else "Competitor"
        self.playstyle = playstyle if playstyle in AI_PLAYSTYLES else "U-Cradle Striker"
        self._stuck_timer: float = 0.0
        self._unstuck_timer: float = 0.0
        self._unstuck_dir: float = 1.0
        self._progress_pos: Tuple[float, float] = (0.0, 0.0)
        self._progress_timer: float = 0.0
        self._time: float = 0.0

    def _safe_loop_side_y(self, my_y: float, ball_y: float) -> float:
        """Choose a loop-around Y offset that stays clear of the North/South walls."""
        if ball_y > ARENA_HALF_W - 0.38:
            return -0.34
        if ball_y < -(ARENA_HALF_W - 0.38):
            return 0.34
        return 0.34 if my_y >= ball_y else -0.34

    def compute_tracks(
        self,
        bot: BotPhysicsState,
        opponent: BotPhysicsState,
        ball_pos: Point3,
        ball_vel: Vec3,
        dt: float,
    ) -> Tuple[float, float]:
        self._time += dt
        if bot.battery_pct <= 0.1 or bot.integrity <= 0.1:
            return (0.0, 0.0)

        # Difficulty tuning
        diff_cfg = {
            "Rookie": {"speed_cap": 0.68, "aim_lead": 0.05, "steer_gain": 1.35, "avoid_foul": False, "save_batt": False},
            "Competitor": {"speed_cap": 0.88, "aim_lead": 0.20, "steer_gain": 2.00, "avoid_foul": True, "save_batt": True},
            "Champion": {"speed_cap": 1.00, "aim_lead": 0.34, "steer_gain": 2.65, "avoid_foul": True, "save_batt": True},
        }[self.difficulty]

        my_pos = bot.np.getPos()
        opp_pos = opponent.np.getPos()
        my_fwd = bot.forward_vec()
        my_heading = math.atan2(my_fwd.y, my_fwd.x)

        # Attack direction: Team A attacks +X goal, Team B attacks -X goal
        attack_x = ARENA_HALF_L + 0.08 if self.team == TEAM_A else -(ARENA_HALF_L + 0.08)
        defend_x = -ARENA_HALF_L + 0.24 if self.team == TEAM_A else (ARENA_HALF_L - 0.24)
        attack_sign = 1.0 if self.team == TEAM_A else -1.0

        # Wall / corner / progress-based unstuck recovery
        if self._unstuck_timer > 0.0:
            self._unstuck_timer -= dt
            return mix_rc_to_tracks(-0.76, self._unstuck_dir * 0.72)

        near_wall = (
            abs(my_pos.x) > ARENA_HALF_L - 0.25
            or abs(my_pos.y) > ARENA_HALF_W - 0.25
            or bot.wall_contact_active
        )
        cmd_effort = abs(bot.last_cmd_l) + abs(bot.last_cmd_r)
        if near_wall and bot.speed_mps() < 0.14 and cmd_effort > 0.45:
            self._stuck_timer += dt
        else:
            self._stuck_timer = max(0.0, self._stuck_timer - dt * 2.0)

        # Progress check catches bots wedged against corners, goalposts, or opponent
        self._progress_timer += dt
        if self._progress_timer >= 0.45:
            moved = math.hypot(my_pos.x - self._progress_pos[0], my_pos.y - self._progress_pos[1])
            self._progress_pos = (my_pos.x, my_pos.y)
            self._progress_timer = 0.0
            if moved < 0.055 and cmd_effort > 0.55:
                self._stuck_timer += 0.42

        if self._stuck_timer > 0.72:
            self._stuck_timer = 0.0
            self._unstuck_timer = 0.55
            # Steer so reversing swings nose cleanly toward arena center
            to_center_angle = math.atan2(-my_pos.y, -my_pos.x)
            center_err = _wrap_angle(to_center_angle - my_heading)
            self._unstuck_dir = 1.0 if center_err >= 0.0 else -1.0
            return mix_rc_to_tracks(-0.76, self._unstuck_dir * 0.72)

        # Predict ball short horizon
        lead = diff_cfg["aim_lead"]
        pred_bx = max(-ARENA_HALF_L + 0.06, min(ARENA_HALF_L - 0.06, ball_pos.x + ball_vel.x * lead))
        pred_by = max(-ARENA_HALF_W + 0.06, min(ARENA_HALF_W - 0.06, ball_pos.y + ball_vel.y * lead))

        # Aim slightly away from opponent goalie when shooting on open goal (Competitor/Champion)
        goal_aim_y = 0.0
        if self.difficulty != "Rookie":
            opp_near_goal = (opp_pos.x * attack_sign) > ARENA_HALF_L - 0.55 and abs(opp_pos.y) < GOAL_HALF_W * 1.4
            if opp_near_goal:
                goal_aim_y = -GOAL_HALF_W * 0.55 if opp_pos.y >= 0.0 else GOAL_HALF_W * 0.55

        # Vector from ball to target opponent goal
        gx = attack_x - pred_bx
        gy = goal_aim_y - pred_by
        gdist = math.hypot(gx, gy) + 1e-5
        gx /= gdist
        gy /= gdist

        # Compute tactical target point (tx, ty) based on playstyle
        dist_ball = math.hypot(pred_bx - my_pos.x, pred_by - my_pos.y)
        opp_dist_ball = math.hypot(pred_bx - opp_pos.x, pred_by - opp_pos.y)
        ball_in_our_half = (pred_bx * attack_sign) < -0.15
        on_wrong_side = ((my_pos.x - pred_bx) * attack_sign) > 0.08
        ball_in_corner = abs(pred_bx) > ARENA_HALF_L - 0.22 and abs(pred_by) > ARENA_HALF_W - 0.22
        ball_on_sideline = abs(pred_by) > ARENA_HALF_W - 0.10

        if ball_in_corner:
            # Corner-dig maneuver: drive cleanly into the ball's inward edge, then spin-flick it out of the 90-deg corner!
            sx = -1.0 if pred_bx > 0.0 else 1.0
            sy = -1.0 if pred_by > 0.0 else 1.0
            if dist_ball < 0.21:
                # Close enough to hook/flick the ball out of the corner with our bracket wing
                # Choose spin direction that sweeps the ball toward arena interior / opponent goal
                to_ball_angle = math.atan2(pred_by - my_pos.y, pred_bx - my_pos.x)
                to_out_angle = math.atan2(sy * 0.65, attack_sign * 0.75)
                sweep_dir = 1.0 if _wrap_angle(to_out_angle - to_ball_angle) >= 0.0 else -1.0
                cap = diff_cfg["speed_cap"]
                return mix_rc_to_tracks(0.18 * cap, sweep_dir * min(1.0, cap + 0.10))
            else:
                # Approach the ball's inner corner edge so we don't jam dead-square into the vertex
                tx = pred_bx + sx * 0.04
                ty = pred_by + sy * 0.04
        elif self.playstyle == "Defensive Blocker":
            if ball_in_our_half and opp_dist_ball < dist_ball + 0.15:
                # Shadow directly between ball and our goal center
                tx = defend_x + (pred_bx - defend_x) * 0.35
                ty = max(-GOAL_HALF_W * 1.15, min(GOAL_HALF_W * 1.15, pred_by * 0.85))
            elif on_wrong_side and self.difficulty != "Rookie":
                side_y = self._safe_loop_side_y(my_pos.y, pred_by)
                tx = pred_bx - attack_sign * 0.26
                ty = pred_by + side_y
            else:
                # Approach safely behind ball to clear & score
                behind = 0.24 if dist_ball > 0.32 else 0.04
                tx = pred_bx - gx * behind
                ty = pred_by - gy * behind

        elif self.playstyle == "Aggressive Rammer":
            if on_wrong_side and ball_in_our_half and self.difficulty != "Rookie":
                # Avoid blasting ball into our own goal when chasing back
                side_y = self._safe_loop_side_y(my_pos.y, pred_by)
                tx = pred_bx - attack_sign * 0.26
                ty = pred_by + side_y
            elif opp_dist_ball < 0.24 and dist_ball > 0.22:
                # Aim for the ball/flank of opponent to knock ball loose
                tx = pred_bx - gx * 0.10
                ty = pred_by - gy * 0.10
            else:
                behind = 0.14 if dist_ball > 0.26 else 0.0
                tx = pred_bx - gx * behind
                ty = pred_by - gy * behind

        else:
            # U-Cradle Striker: carefully line up behind ball on shot axis, then cradle & drive into goal
            if on_wrong_side:
                # Loop around ball on the open side to avoid own-goal pushes & wall pins
                side_y = self._safe_loop_side_y(my_pos.y, pred_by)
                tx = pred_bx - attack_sign * 0.28
                ty = pred_by + side_y
            else:
                # Align neatly behind ball, then drive straight through when lined up
                dot_align = ((pred_bx - my_pos.x) * gx + (pred_by - my_pos.y) * gy) / (dist_ball + 1e-5)
                if dist_ball < 0.28 and dot_align > 0.78:
                    # Ball is cradled in front! Drive straight toward open goal!
                    tx = attack_x
                    ty = goal_aim_y
                else:
                    behind = min(0.30, max(0.10, dist_ball * 0.55))
                    tx = pred_bx - gx * behind
                    ty = pred_by - gy * behind

        # Keep sideline approaches slightly inside the wall so we sweep the ball instead of pinning it
        if ball_on_sideline and not ball_in_corner and dist_ball < 0.26 and not on_wrong_side:
            inward_y = -1.0 if pred_by > 0.0 else 1.0
            ty = pred_by + inward_y * 0.05

        # Subtle kickoff angle offset so symmetrical AI vs AI kickoffs deflect into lively open play
        if abs(pred_bx) < 0.08 and abs(pred_by) < 0.08 and ball_vel.length() < 0.12 and dist_ball < 0.65:
            kickoff_y = 0.045 if self.team == TEAM_A else -0.035
            if self.playstyle == "Aggressive Rammer":
                kickoff_y = -kickoff_y
            ty += kickoff_y

        # Rear-hit foul avoidance (Competitor & Champion):
        # If opponent is right in front of us facing away from us, sidestep & ease throttle so we don't rear-end them!
        foul_brake = 1.0
        if diff_cfg["avoid_foul"]:
            to_opp_x = opp_pos.x - my_pos.x
            to_opp_y = opp_pos.y - my_pos.y
            d_opp = math.hypot(to_opp_x, to_opp_y)
            if 0.14 < d_opp < 0.54:
                opp_fwd = opponent.forward_vec()
                n_ox, n_oy = to_opp_x / d_opp, to_opp_y / d_opp
                opp_facing_away = (n_ox * opp_fwd.x + n_oy * opp_fwd.y) > 0.52
                in_my_path = (n_ox * my_fwd.x + n_oy * my_fwd.y) > 0.54
                if opp_facing_away and in_my_path:
                    # Offset perpendicular to opponent to flank cleanly without rear-ending
                    perp_x, perp_y = -n_oy, n_ox
                    side = 1.0 if (perp_x * (pred_bx - my_pos.x) + perp_y * (pred_by - my_pos.y)) >= 0 else -1.0
                    # Flip flank side if chosen flank pushes straight into a boundary wall
                    cand_x = my_pos.x + (n_ox * 0.26 + perp_x * side * 0.42)
                    cand_y = my_pos.y + (n_oy * 0.26 + perp_y * side * 0.42)
                    if abs(cand_x) > ARENA_HALF_L - 0.16 or abs(cand_y) > ARENA_HALF_W - 0.16:
                        side = -side
                    tx = my_pos.x + (n_ox * 0.26 + perp_x * side * 0.42)
                    ty = my_pos.y + (n_oy * 0.26 + perp_y * side * 0.42)
                    if d_opp < 0.34:
                        foul_brake = 0.62

        # Clamp target comfortably inside arena walls (after foul-avoidance offset too!)
        tx = max(-ARENA_HALF_L + 0.14, min(ARENA_HALF_L - 0.14, tx))
        ty = max(-ARENA_HALF_W + 0.14, min(ARENA_HALF_W - 0.14, ty))

        # Steering & throttle controller
        dx = tx - my_pos.x
        dy = ty - my_pos.y
        target_angle = math.atan2(dy, dx)
        err = _wrap_angle(target_angle - my_heading)

        steer = max(-1.0, min(1.0, err * diff_cfg["steer_gain"]))

        # If target is sharply behind us and close, pivot rapidly in place (classic skid-steer!)
        if abs(err) > 1.35:
            throttle = -0.25 if dist_ball < 0.35 else 0.05
        elif abs(err) > 0.70:
            throttle = 0.42
        else:
            throttle = 1.0

        throttle *= foul_brake

        # Battery conservation when battery gets low (<30%) on smart tiers
        cap = diff_cfg["speed_cap"]
        if diff_cfg["save_batt"] and bot.battery_pct < 28.0:
            cap = min(cap, 0.72)

        # Subtle Rookie imperfection so Rookie feels human & beatable
        if self.difficulty == "Rookie":
            steer += 0.12 * math.sin(self._time * 2.1)

        return mix_rc_to_tracks(throttle * cap, steer * min(1.0, cap + 0.12))
