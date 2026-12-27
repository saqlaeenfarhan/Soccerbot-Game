"""3D rigid-body physics world for the Robo Soccer 3D Simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from panda3d.bullet import (
    BulletBoxShape,
    BulletConvexHullShape,
    BulletRigidBodyNode,
    BulletSphereShape,
    BulletWorld,
)
from panda3d.core import BitMask32, NodePath, Point3, TransformState, Vec3

from .bot_config import BotConfig
from .constants import (
    ARENA_HALF_L,
    ARENA_HALF_W,
    ARENA_LENGTH,
    ARENA_WIDTH,
    BALL_MASS,
    BALL_RADIUS,
    CM_TO_M,
    GOAL_DEPTH,
    GOAL_HALF_W,
    GOAL_HEIGHT,
    GOAL_WIDTH,
    PHYSICS_FIXED_DT,
    PHYSICS_MAX_SUBSTEPS,
    REAR_FOUL_COOLDOWN_SEC,
    REAR_FOUL_MIN_IMPACT_SPEED,
    RECKLESS_DQ_IMPACT_SPEED,
    START_OFFSET_X,
    TEAM_A,
    TEAM_B,
    WALL_HEIGHT,
    WALL_THICKNESS,
)


@dataclass
class CollisionReport:
    """Events generated during a physics frame for referee, damage, FX, and audio."""

    bot_collision_speed: float = 0.0
    bot_impact_pos: Optional[Point3] = None
    bot_impact_is_metal: bool = True
    bot_impact_both_metal: bool = True
    ball_hit_speed: float = 0.0
    ball_wall_hit_speed: float = 0.0
    pinch_shot_speed: float = 0.0
    wall_hit_speeds: List[float] = field(default_factory=lambda: [0.0, 0.0])
    wall_slide_speeds: List[float] = field(default_factory=lambda: [0.0, 0.0])
    bot_drift_intensity: List[float] = field(default_factory=lambda: [0.0, 0.0])
    bot_overheat: List[float] = field(default_factory=lambda: [0.0, 0.0])
    wedge_lift_victim: Optional[int] = None    # TEAM_A or TEAM_B if scooped/lifted by lower wedge
    rear_foul_offender: Optional[int] = None   # TEAM_A or TEAM_B if rear-hit occurred
    rear_foul_reckless_dq: bool = False        # True if rear hit permanently broke victim
    bots_in_contact: bool = False
    both_pushing_ball: bool = False
    goal_scored_by: Optional[int] = None       # TEAM_A scored in +X goal, TEAM_B in -X goal


class BotPhysicsState:
    """Dynamic 3D rigid body + live electrical/structural telemetry for one SoccerBot."""

    def __init__(self, team: int, cfg: BotConfig, world: BulletWorld, parent: NodePath) -> None:
        self.team = team
        self.cfg = cfg.clamped()
        self.world = world
        self.parent = parent
        self.perf = self.cfg.derived_performance()

        # Live ultra-realistic telemetry
        self.max_integrity: float = self.perf["max_integrity"]
        self.integrity: float = self.max_integrity
        self.battery_pct: float = 100.0        # 0..100 %
        self.live_voltage: float = self.cfg.voltage_v
        self.wheel_spin_l: float = 0.0         # Radians (for visual wheel animation)
        self.wheel_spin_r: float = 0.0
        self.last_cmd_l: float = 0.0
        self.last_cmd_r: float = 0.0
        self.eff_cmd_l: float = 0.0            # ESC-ramped motor drive output (-1..1)
        self.eff_cmd_r: float = 0.0
        self.stall_factor: float = 0.0         # 0..1: pushing-lock motor stall intensity
        self.motor_temp_c: float = 28.0        # Live motor/ESC temperature in Celsius
        self.thermal_cutoff: bool = False      # Brief ESC thermal protection latch (>= 105 C)
        self.damage_wobble_phase: float = 0.0
        self.wall_contact_active: bool = False
        self.drift_intensity: float = 0.0
        self.lift_fraction: float = 0.0        # 0..1: wheels lifted by opponent's lower wedge
        self.traction_scale: float = 1.0       # 0.25..1.0: effective wheel traction
        self.floor_scrape_active: bool = False
        self.prev_v_fwd: float = 0.0           # For longitudinal weight-transfer acceleration
        self.accel_fwd: float = 0.0            # Smoothed forward accel (m/s^2)
        self.tire_slip_active: bool = False    # True when lateral tire slip exceeds peak grip
        self.left_drive_hp: float = 1.0        # 0.35..1.0 localized left drivetrain health
        self.right_drive_hp: float = 1.0       # 0.35..1.0 localized right drivetrain health
        self.bracket_bend_cm: float = 0.0      # 0.0..0.9 cm front bracket knock/bend until repaired
        self.shock_glitch_timer: float = 0.0   # Brief receiver/ESC micro-stutter on extreme hits

        self.body = BulletRigidBodyNode(f"bot_body_{team}")
        self.np: NodePath = parent.attachNewNode(self.body)
        self.np.setCollideMask(BitMask32.allOn())
        self._build_collision_shapes()
        self.world.attachRigidBody(self.body)

    def _build_collision_shapes(self) -> None:
        """Build level compound collision shapes matching chassis + selected front bracket."""
        cfg = self.cfg
        L = cfg.chassis_length_cm * CM_TO_M
        W = cfg.chassis_width_cm * CM_TO_M
        H = cfg.chassis_height_cm * CM_TO_M
        wheel_r = (cfg.wheel_diameter_cm * 0.5) * CM_TO_M

        # Rigid-body origin at low CoM height; main chassis floor plane rests strictly at z=0.0 (local -com_z)
        self.com_z = max(0.026, wheel_r * 0.92)
        body_h = max(0.044, H * 0.62)
        body_center_z = (body_h * 0.5) - self.com_z

        # If wedge has a deep inward pocket extending into chassis nose, shorten main box front slightly
        inward_cut = 0.0
        if cfg.bracket_shape == "wedge" and cfg.pocket_depth_cm > cfg.bracket_depth_cm:
            inward_cut = (cfg.pocket_depth_cm - cfg.bracket_depth_cm) * CM_TO_M
        eff_L = max(0.09, L - inward_cut)
        body_cx = -inward_cut * 0.5

        # Main chassis + 4-wheel flat contact footprint with chamfered outer corners (prevents wall corner snagging!)
        hx, hy = eff_L * 0.5, W * 0.5
        ch = min(0.018, hx * 0.22, hy * 0.22)
        z0 = -self.com_z
        z1 = body_h - self.com_z
        chassis_hull = BulletConvexHullShape()
        chassis_hull.setMargin(0.002)
        oct_pts = (
            (body_cx + hx, -hy + ch),
            (body_cx + hx, hy - ch),
            (body_cx + hx - ch, hy),
            (body_cx - hx + ch, hy),
            (body_cx - hx, hy - ch),
            (body_cx - hx, -hy + ch),
            (body_cx - hx + ch, -hy),
            (body_cx + hx - ch, -hy),
        )
        for px, py in oct_pts:
            chassis_hull.addPoint(Point3(px, py, z0))
            chassis_hull.addPoint(Point3(px, py, z1))
        self.body.addShape(chassis_hull)

        # Front bracket physical colliders — reflect ground clearance, ball gap, AND bracket angle Theta!
        front_x = L * 0.5
        b_len = cfg.bracket_length_cm * CM_TO_M
        prot = cfg.bracket_depth_cm * CM_TO_M
        bh = cfg.bracket_height_cm * CM_TO_M
        gap_m = cfg.bracket_gap_cm * CM_TO_M
        pocket_d = cfg.pocket_depth_cm * CM_TO_M
        flare_deg = max(0.0, cfg.bracket_angle_deg - 90.0)
        flare_rad = math.radians(flare_deg)
        clearance_m = max(0.005, cfg.bracket_clearance_cm * CM_TO_M)
        bracket_z_bot = clearance_m - self.com_z
        bz = bracket_z_bot + bh * 0.5

        if cfg.bracket_shape == "wedge":
            # Level Low Flat Wedge with editable gap, height, inward pocket, AND flared cheeks (Theta >= 90 deg)
            w_span = min(W, max(0.135, b_len))
            tip_x = front_x + prot
            pocket_half_w = min(w_span * 0.42, max(0.036, gap_m * 0.5))
            cheek_w = max(0.018, w_span * 0.5 - pocket_half_w)
            cheek_flare = flare_deg * 0.60
            z_top = bracket_z_bot + bh
            z_lip = bracket_z_bot + min(0.018, bh * 0.45)

            if pocket_d <= 0.003:
                hy = w_span * 0.5
                hull = BulletConvexHullShape()
                hull.setMargin(0.002)
                for pt in (
                    Point3(front_x - 0.004, -hy, bracket_z_bot),
                    Point3(front_x - 0.004, hy, bracket_z_bot),
                    Point3(front_x - 0.004, -hy, z_top),
                    Point3(front_x - 0.004, hy, z_top),
                    Point3(tip_x, -hy, bracket_z_bot),
                    Point3(tip_x, hy, bracket_z_bot),
                    Point3(tip_x, -hy, z_lip),
                    Point3(tip_x, hy, z_lip),
                ):
                    hull.addPoint(pt)
                self.body.addShape(hull)
            else:
                pocket_back_x = tip_x - pocket_d
                cheek_back_x = min(front_x - 0.004, pocket_back_x - 0.008)
                cheek_len = tip_x - cheek_back_x
                hcw = cheek_w * 0.5
                for sy in (-1.0, 1.0):
                    hull = BulletConvexHullShape()
                    hull.setMargin(0.002)
                    for pt in (
                        Point3(0.0, -hcw, bracket_z_bot),
                        Point3(0.0, hcw, bracket_z_bot),
                        Point3(0.0, -hcw, z_top),
                        Point3(0.0, hcw, z_top),
                        Point3(cheek_len, -hcw, bracket_z_bot),
                        Point3(cheek_len, hcw, bracket_z_bot),
                        Point3(cheek_len, -hcw, z_lip),
                        Point3(cheek_len, hcw, z_lip),
                    ):
                        hull.addPoint(pt)
                    ts = TransformState.makePosHpr(
                        Point3(cheek_back_x, sy * (pocket_half_w + hcw), 0.0),
                        Vec3(sy * cheek_flare, 0.0, 0.0),
                    )
                    self.body.addShape(hull, ts)

                back_h = max(0.024, bh * 0.88)
                self.body.addShape(
                    BulletBoxShape(Vec3(0.008, pocket_half_w + 0.004, back_h * 0.5)),
                    TransformState.makePos(Point3(pocket_back_x - 0.004, 0.0, bracket_z_bot + back_h * 0.5)),
                )

        elif cfg.bracket_shape == "u_cradle":
            mouth_half = min(W * 0.46, max(0.036, gap_m * 0.5))
            self.body.addShape(
                BulletBoxShape(Vec3(0.008, mouth_half + 0.008, bh * 0.5)),
                TransformState.makePos(Point3(front_x + 0.010, 0.0, bz)),
            )
            arm_len = prot
            for sy in (-1.0, 1.0):
                cx = front_x + 0.010 + math.cos(flare_rad) * (arm_len * 0.5)
                cy = sy * (mouth_half + math.sin(flare_rad) * (arm_len * 0.5))
                ts = TransformState.makePosHpr(Point3(cx, cy, bz), Vec3(sy * flare_deg, 0, 0))
                self.body.addShape(BulletBoxShape(Vec3(arm_len * 0.5, 0.008, bh * 0.5)), ts)

        elif cfg.bracket_shape == "v_scoop":
            wing_len = max(0.055, min(prot * 1.45, b_len * 0.45))
            throat_half = min(W * 0.42, max(0.036, gap_m * 0.5))
            eff_flare = flare_deg
            rad = math.radians(eff_flare)
            self.body.addShape(
                BulletBoxShape(Vec3(0.009, throat_half + 0.004, bh * 0.5)),
                TransformState.makePos(Point3(front_x + 0.008, 0.0, bz)),
            )
            for sy in (-1.0, 1.0):
                cx = front_x + 0.010 + math.cos(rad) * (wing_len * 0.5)
                cy = sy * (throat_half + math.sin(rad) * (wing_len * 0.5))
                ts = TransformState.makePosHpr(Point3(cx, cy, bz), Vec3(sy * eff_flare, 0, 0))
                self.body.addShape(BulletBoxShape(Vec3(wing_len * 0.5, 0.008, bh * 0.5)), ts)

        else:
            # Heavy reinforced bumper supporting BOTH editable ball gap AND swept wing angle
            span = min(W + 0.01, max(0.14, b_len))
            sweep_deg = flare_deg * 0.50
            if pocket_d > 0.005:
                pocket_half_w = min(span * 0.42, max(0.036, gap_m * 0.5))
                side_w = max(0.018, span * 0.5 - pocket_half_w)
                for sy in (-1.0, 1.0):
                    cy = sy * (pocket_half_w + side_w * 0.5)
                    ts = TransformState.makePosHpr(Point3(front_x + prot * 0.5, cy, bz), Vec3(sy * sweep_deg, 0, 0))
                    self.body.addShape(BulletBoxShape(Vec3(prot * 0.5, side_w * 0.5, bh * 0.5)), ts)
                self.body.addShape(
                    BulletBoxShape(Vec3(0.008, pocket_half_w + 0.004, bh * 0.5)),
                    TransformState.makePos(Point3(front_x + prot - pocket_d, 0.0, bz)),
                )
            else:
                half_s = span * 0.5
                for sy in (-1.0, 1.0):
                    ts = TransformState.makePosHpr(
                        Point3(front_x + prot * 0.5, sy * (half_s * 0.5), bz),
                        Vec3(-sy * sweep_deg * 0.65, 0, 0),
                    )
                    self.body.addShape(BulletBoxShape(Vec3(prot * 0.5, half_s * 0.5, bh * 0.5)), ts)

        self.body.setMass(cfg.weight_kg)
        self.body.setFriction(self.perf["wall_friction"])
        self.body.setRestitution(self.perf["restitution"])
        self.body.setLinearDamping(0.18)
        self.body.setAngularDamping(0.55)
        self.body.setDeactivationEnabled(False)
        self.body.setCcdMotionThreshold(0.012)
        self.body.setCcdSweptSphereRadius(0.045)

    def rebuild(self, new_cfg: BotConfig) -> None:
        """Replace rigid-body collision shapes & mass after halftime re-tuning."""
        pos = self.np.getPos()
        hpr = self.np.getHpr()
        self.world.removeRigidBody(self.body)
        self.np.removeNode()

        self.cfg = new_cfg.clamped()
        self.perf = self.cfg.derived_performance()
        self.max_integrity = self.perf["max_integrity"]
        self.integrity = self.max_integrity
        self.battery_pct = 100.0
        self.live_voltage = self.cfg.voltage_v
        self.left_drive_hp = 1.0
        self.right_drive_hp = 1.0
        self.bracket_bend_cm = 0.0
        self.shock_glitch_timer = 0.0
        self.motor_temp_c = 28.0
        self.thermal_cutoff = False

        self.body = BulletRigidBodyNode(f"bot_body_{self.team}")
        self.np = self.parent.attachNewNode(self.body)
        self.np.setCollideMask(BitMask32.allOn())
        self._build_collision_shapes()
        self.world.attachRigidBody(self.body)
        self.reset_pose(pos, hpr.x)

    def reset_pose(self, pos: Point3, heading_deg: float) -> None:
        self.np.setPos(pos.x, pos.y, self.com_z + 0.005)
        self.np.setHpr(heading_deg, 0.0, 0.0)
        self.body.setLinearVelocity(Vec3(0, 0, 0))
        self.body.setAngularVelocity(Vec3(0, 0, 0))
        self.body.clearForces()
        self.lift_fraction = 0.0
        self.traction_scale = 1.0
        self.floor_scrape_active = False
        self.eff_cmd_l = 0.0
        self.eff_cmd_r = 0.0
        self.stall_factor = 0.0
        self.thermal_cutoff = False
        self.prev_v_fwd = 0.0
        self.accel_fwd = 0.0
        self.tire_slip_active = False
        self.shock_glitch_timer = 0.0

    def effective_clearance_cm(self) -> float:
        """Effective leading-edge ground clearance (cm) with bracket shape, pitch, & bracket bend."""
        shape_bias = {
            "wedge": -0.25,
            "v_scoop": -0.10,
            "u_cradle": 0.0,
            "bumper": 0.30,
        }.get(self.cfg.bracket_shape, 0.0)
        # Hard acceleration squats rear (+clearance); hard braking dives nose (-clearance)
        pitch_shift_cm = max(-0.26, min(0.28, self.accel_fwd * 0.032))
        return max(0.05, self.cfg.bracket_clearance_cm + shape_bias + pitch_shift_cm + self.bracket_bend_cm)

    def apply_localized_damage(self, world_hit_pos: Point3, dmg_amount: float, impact_speed: float) -> None:
        """Route impact damage to left/right drivetrain, front bracket bend, or brief ESC shock."""
        if dmg_amount <= 0.0:
            return
        self.integrity = max(0.0, self.integrity - dmg_amount)
        fwd = self.forward_vec()
        fwd_h = Vec3(fwd.x, fwd.y, 0.0)
        if fwd_h.lengthSquared() > 1e-4:
            fwd_h.normalize()
        else:
            fwd_h = Vec3(1.0, 0.0, 0.0)
        left_h = Vec3(-fwd_h.y, fwd_h.x, 0.0)
        rel = world_hit_pos - self.np.getPos()
        local_fwd = rel.dot(fwd_h)
        local_left = rel.dot(left_h)

        # Side impacts weaken that side's drivetrain -> asymmetric steering pull until repaired
        if local_left > 0.025:
            self.left_drive_hp = max(0.38, self.left_drive_hp - dmg_amount * 0.011)
        elif local_left < -0.025:
            self.right_drive_hp = max(0.38, self.right_drive_hp - dmg_amount * 0.011)

        # Heavy front hits slightly bend/loosen the front bracket, raising clearance until repaired
        if local_fwd > 0.04 and dmg_amount > 1.5:
            self.bracket_bend_cm = min(0.90, self.bracket_bend_cm + dmg_amount * 0.014)

        # Extreme shock impact jars battery/ESC connector for a brief 0.10-0.18s micro-stutter
        if impact_speed > 2.05:
            self.shock_glitch_timer = max(
                self.shock_glitch_timer,
                min(0.18, 0.09 + (impact_speed - 2.05) * 0.07),
            )

    def wedge_scoop_power(self) -> float:
        """How effectively this bracket shape slides under an opponent (0..1)."""
        return {
            "wedge": 1.0,
            "v_scoop": 0.78,
            "u_cradle": 0.50,
            "bumper": 0.15,
        }.get(self.cfg.bracket_shape, 0.35)

    def full_service(self) -> None:
        """Free halftime maintenance: restore 100% integrity, drivetrain, bracket, thermals, & battery."""
        self.integrity = self.max_integrity
        self.battery_pct = 100.0
        self.live_voltage = self.cfg.voltage_v
        self.motor_temp_c = 28.0
        self.thermal_cutoff = False
        self.stall_factor = 0.0
        self.left_drive_hp = 1.0
        self.right_drive_hp = 1.0
        self.bracket_bend_cm = 0.0
        self.shock_glitch_timer = 0.0

    def integrity_pct(self) -> float:
        return max(0.0, min(100.0, 100.0 * self.integrity / max(1.0, self.max_integrity)))

    def forward_vec(self) -> Vec3:
        q = self.np.getQuat()
        v = q.xform(Vec3(1, 0, 0))
        v.normalize()
        return v

    def right_vec(self) -> Vec3:
        q = self.np.getQuat()
        v = q.xform(Vec3(0, -1, 0))
        v.normalize()
        return v

    def up_vec(self) -> Vec3:
        q = self.np.getQuat()
        v = q.xform(Vec3(0, 0, 1))
        v.normalize()
        return v

    def is_grounded(self) -> bool:
        up = self.up_vec()
        return self.np.getZ() < self.com_z + 0.045 and up.z > 0.65

    def is_flipped(self) -> bool:
        return self.up_vec().z < 0.35

    def apply_drive(self, left_cmd: float, right_cmd: float, dt: float, drain_battery: bool = True) -> None:
        """Apply 4WD differential-drive forces, ESC ramp, stall thermals, tire grip, and battery drain."""
        left_cmd = max(-1.0, min(1.0, left_cmd))
        right_cmd = max(-1.0, min(1.0, right_cmd))
        self.last_cmd_l = left_cmd
        self.last_cmd_r = right_cmd

        # ESC / DC motor spool-up & direction-reversal backlash (higher voltage spools snappier)
        v_norm = (self.cfg.voltage_v - 12.0) / 12.0
        spool_rate = 12.5 + 7.5 * v_norm  # 12.5/s at 12V, 20.0/s at 24V
        for attr, target in (("eff_cmd_l", left_cmd), ("eff_cmd_r", right_cmd)):
            cur = getattr(self, attr)
            # Reversing across zero incurs slight commutator/gearbox backlash ramp
            rate = spool_rate * (0.72 if (cur * target < -0.05) else 1.0)
            step = rate * dt
            if target > cur:
                cur = min(target, cur + step)
            else:
                cur = max(target, cur - step)
            setattr(self, attr, cur)

        cmd_l = self.eff_cmd_l * self.left_drive_hp
        cmd_r = self.eff_cmd_r * self.right_drive_hp
        effort = 0.5 * (abs(cmd_l) + abs(cmd_r))

        # Brief receiver/ESC micro-stutter after extreme shock impacts
        if self.shock_glitch_timer > 0.0:
            self.shock_glitch_timer = max(0.0, self.shock_glitch_timer - dt)
            shock_factor = 0.18
        else:
            shock_factor = 1.0

        # Measure motor stall intensity (high throttle command while pinned/pushing at near-zero speed)
        vel = self.body.getLinearVelocity()
        ang_z = self.body.getAngularVelocity().z
        fwd = self.forward_vec()
        fwd_speed = vel.dot(fwd)
        half_track = (self.cfg.chassis_width_cm * CM_TO_M) * 0.45
        actual_motion = abs(fwd_speed) + abs(ang_z) * half_track
        expected_motion = effort * max(0.5, self.perf["max_speed"])
        if self.is_grounded() and effort > 0.30 and expected_motion > 0.25:
            speed_ratio = actual_motion / expected_motion
            raw_stall = max(0.0, min(1.0, (0.35 - speed_ratio) / 0.30)) * effort
            self.stall_factor += (raw_stall - self.stall_factor) * min(1.0, dt * 8.0)
        else:
            self.stall_factor = max(0.0, self.stall_factor - dt * 6.0)

        # Motor & ESC thermal model (normal driving warms mildly; stalled pushing heats rapidly)
        ambient_c = 28.0
        v_heat_scale = 0.72 + 0.48 * v_norm
        heat_rate = (2.6 * effort * effort + 16.5 * self.stall_factor * self.stall_factor) * v_heat_scale
        cool_rate = (0.14 + 0.08 * (1.0 - effort)) * max(0.0, self.motor_temp_c - ambient_c)
        self.motor_temp_c = max(ambient_c, min(115.0, self.motor_temp_c + (heat_rate - cool_rate) * dt))

        if self.motor_temp_c >= 105.0:
            self.thermal_cutoff = True
        elif self.motor_temp_c <= 90.0:
            self.thermal_cutoff = False

        if self.thermal_cutoff:
            thermal_factor = 0.25
        elif self.motor_temp_c > 80.0:
            thermal_factor = 1.0 - 0.48 * ((self.motor_temp_c - 80.0) / 25.0)
        else:
            thermal_factor = 1.0

        # Battery voltage sag (deepens under stall current) & drain (higher draw when stalled!)
        stall_drain_mult = 1.0 + 1.85 * self.stall_factor
        if drain_battery and self.battery_pct > 0.0:
            drain = (0.04 + 0.96 * effort * stall_drain_mult) * self.perf["battery_drain_rate"] * 100.0 * dt
            self.battery_pct = max(0.0, self.battery_pct - drain)

        batt_factor = 1.0
        if self.battery_pct <= 0.01:
            batt_factor = 0.0
            self.live_voltage = 0.0
        else:
            # Realistic LiPo discharge curve + extra voltage sag during high-amp motor stalls
            sag = 0.86 + 0.14 * min(1.0, self.battery_pct / 25.0)
            load_drop = 1.0 - 0.04 * effort - 0.14 * self.stall_factor
            self.live_voltage = self.cfg.voltage_v * sag * load_drop
            batt_factor = sag * (1.0 - 0.10 * self.stall_factor)

        # Structural damage performance impact
        int_frac = self.integrity / max(1.0, self.max_integrity)
        if int_frac <= 0.01:
            dmg_factor = 0.0
        elif int_frac < 0.55:
            dmg_factor = 0.45 + 0.55 * (int_frac / 0.55)
        else:
            dmg_factor = 1.0

        # Subtle steering wobble when drivetrain is damaged (<50% integrity)
        wobble = 0.0
        if 0.01 < int_frac < 0.50 and effort > 0.15:
            self.damage_wobble_phase += dt * 11.0
            wobble = (0.50 - int_frac) * 0.45 * math.sin(self.damage_wobble_phase)

        power = batt_factor * dmg_factor * thermal_factor * shock_factor

        # Animate wheel rotation cleanly around Y-axle matching exact ground rolling + slip
        wheel_r = (self.cfg.wheel_diameter_cm * 0.5) * CM_TO_M
        if self.is_grounded():
            v_l = fwd_speed - ang_z * half_track
            v_r = fwd_speed + ang_z * half_track
            cmd_v_l = cmd_l * self.perf["max_speed"] * power
            cmd_v_r = cmd_r * self.perf["max_speed"] * power
            self.wheel_spin_l += ((v_l + (cmd_v_l - v_l) * 0.25) / wheel_r) * dt
            self.wheel_spin_r += ((v_r + (cmd_v_r - v_r) * 0.25) / wheel_r) * dt
        else:
            self.wheel_spin_l += ((cmd_l * self.perf["max_speed"] * power) / wheel_r) * dt
            self.wheel_spin_r += ((cmd_r * self.perf["max_speed"] * power) / wheel_r) * dt

        if not self.is_grounded():
            self.lift_fraction = max(0.0, self.lift_fraction - dt * 2.5)
            self.traction_scale = 0.0
            self.floor_scrape_active = False
            return

        # Smoothly decay wedge-lift traction penalty once opponent releases us
        self.lift_fraction = max(0.0, self.lift_fraction - dt * 4.2)
        # Also penalize traction naturally if chassis is physically tilted or elevated off the floor
        z_lift = max(0.0, (self.np.getZ() - (self.com_z + 0.008)) / 0.025)
        tilt_lift = max(0.0, (0.985 - self.up_vec().z) / 0.08)
        combined_lift = min(1.0, max(self.lift_fraction, min(0.85, z_lift * 0.65 + tilt_lift * 0.45)))
        self.traction_scale = max(0.28, 1.0 - 0.68 * combined_lift)

        throttle = 0.5 * (cmd_l + cmd_r)
        steer = 0.5 * (cmd_r - cmd_l) + wobble  # +steer = CCW (+Z yaw / turn left)

        # Horizontal forward & lateral axes
        fwd_h = Vec3(fwd.x, fwd.y, 0.0)
        if fwd_h.lengthSquared() < 1e-6:
            return
        fwd_h.normalize()
        lat_h = Vec3(-fwd_h.y, fwd_h.x, 0.0)

        v_fwd = vel.dot(fwd_h)
        v_lat = vel.dot(lat_h)

        # Smoothed longitudinal acceleration for weight-transfer pitch dive/squat
        raw_accel = max(-10.0, min(10.0, (v_fwd - self.prev_v_fwd) / max(dt, 1.0 / 240.0)))
        self.accel_fwd += (raw_accel - self.accel_fwd) * min(1.0, dt * 10.0)
        self.prev_v_fwd = v_fwd

        max_spd = self.perf["max_speed"] * max(0.15, power)
        drive_f = self.perf["drive_force"] * power * self.traction_scale

        # Longitudinal thrust with smooth motor torque curve (strong low-end torque, tapers near max_spd)
        if power > 0.0 and abs(throttle) > 0.02:
            target_v = throttle * max_spd
            dv = target_v - v_fwd
            thrust = max(-drive_f, min(drive_f, dv * self.cfg.weight_kg * 7.2 * self.traction_scale))
            self.body.applyCentralForce(fwd_h * thrust)
        else:
            # Motor regenerative / gear braking when neutral
            brake = -v_fwd * self.cfg.weight_kg * 3.8 * self.traction_scale
            self.body.applyCentralForce(fwd_h * brake)

        # Ultra-low bracket clearance (< 0.75 cm) risks subtle floor-seam scraping at high speed
        self.floor_scrape_active = False
        if self.cfg.bracket_clearance_cm < 0.75 and abs(v_fwd) > 0.85:
            px = self.np.getX()
            near_seam = abs(px) < 0.032 or abs(abs(px) - 0.76) < 0.032
            if near_seam:
                self.floor_scrape_active = True
                scrape_sev = (0.75 - self.cfg.bracket_clearance_cm) / 0.45
                scrape_drag = -math.copysign(1.0, v_fwd) * self.cfg.weight_kg * (1.8 + 2.4 * scrape_sev) * min(1.4, abs(v_fwd))
                self.body.applyCentralForce(fwd_h * scrape_drag)

        # Track drift & wheel-spin intensity for rear-wheel dust puffs
        stalled_spin = max(0.0, effort - (abs(v_fwd) / max(0.4, max_spd)))
        self.drift_intensity = max(0.0, min(1.0, max((abs(v_lat) - 0.38) / 0.85, (stalled_spin - 0.42) * 1.4)))

        # Non-linear tire slip curve: peak static grip up to slip threshold, then kinetic slide (~74% peak)
        wall_relax = 0.55 if self.wall_contact_active else 1.0
        grip_mult = wall_relax * self.traction_scale
        peak_lat = self.cfg.weight_kg * 9.81 * (0.72 + 0.78 * self.cfg.tire_grip) * grip_mult
        v_lat_peak = 0.18 + 0.24 * self.cfg.tire_grip
        abs_vlat = abs(v_lat)
        if abs_vlat <= v_lat_peak:
            self.tire_slip_active = False
            lat_force = -v_lat * self.cfg.weight_kg * self.perf["lateral_grip"] * grip_mult
            lat_force = max(-peak_lat, min(peak_lat, lat_force))
        else:
            # Past peak tire slip: break into controllable kinetic drift plateau
            self.tire_slip_active = True
            excess = min(1.0, (abs_vlat - v_lat_peak) / 0.75)
            slide_mu = 1.0 - 0.26 * excess
            lat_force = -math.copysign(peak_lat * slide_mu, v_lat)
        self.body.applyCentralForce(lat_h * lat_force)

        # Skid-steer yaw torque (inertia- & dt-bounded so compact bots & low FPS stay rock-solid)
        eff_dt = max(dt, 1.0 / 240.0)
        inertia = self.body.getInertia()
        i_z = max(0.002, float(inertia.z))
        i_tilt = max(0.0015, min(float(inertia.x), float(inertia.y)))

        ang_vel = self.body.getAngularVelocity()
        max_yaw_rate = (5.8 + 2.4 * ((self.cfg.voltage_v - 12.0) / 12.0)) * max(0.2, power)
        target_yaw = steer * max_yaw_rate
        yaw_gain = 0.16 if (self.wall_contact_active and abs(steer) < 0.12) else 0.48
        raw_yaw_k = self.perf["turn_torque"] * yaw_gain
        safe_yaw_k = min(raw_yaw_k, 0.65 * i_z / eff_dt)
        yaw_torque = (target_yaw - ang_vel.z) * safe_yaw_k
        yaw_torque = max(-self.perf["turn_torque"], min(self.perf["turn_torque"], yaw_torque))
        self.body.applyTorque(Vec3(0.0, 0.0, yaw_torque))

        # Height / CoG weight-transfer pitch (squat/dive) & cornering body roll (real CoG height mechanics!)
        cog_h_w = self.cfg.chassis_height_cm / max(12.0, self.cfg.chassis_width_cm)
        cog_h_l = self.cfg.chassis_height_cm / max(12.0, self.cfg.chassis_length_cm)
        h_m = self.cfg.chassis_height_cm * CM_TO_M
        up = self.up_vec()
        if up.z > 0.45:
            # Longitudinal pitch torque: accel_fwd > 0 squats rear (nose up), braking dives nose
            pitch_cap = 0.18 * i_tilt / eff_dt
            pitch_tau = max(-pitch_cap, min(pitch_cap, -self.accel_fwd * self.cfg.weight_kg * (h_m * 0.42)))
            # Centrifugal cornering roll torque: F_lat * CoG_height lifts inside wheels on tall narrow builds
            lat_accel = max(-9.0, min(9.0, v_fwd * ang_vel.z))
            if up.z > 0.992:
                # Cap relative to gravity tipping torque m*g*(W/2) so tall bots visibly lean 2-6 deg without flipping
                grav_tip = self.cfg.weight_kg * 9.81 * (self.cfg.chassis_width_cm * CM_TO_M * 0.5)
                roll_cap = grav_tip * 1.45
                roll_tau = max(
                    -roll_cap,
                    min(roll_cap, -lat_accel * self.cfg.weight_kg * (h_m * 0.68) * cog_h_w),
                )
            else:
                roll_tau = 0.0
            wt_torque = lat_h * pitch_tau + fwd_h * roll_tau

            tilt_axis = up.cross(Vec3(0, 0, 1))
            lift_relax = 1.0 - 0.55 * self.lift_fraction
            cog_stiff = max(0.75, min(1.15, 1.18 - 0.32 * cog_h_w))
            k_p = min(self.cfg.weight_kg * 4.6 * lift_relax * cog_stiff, 0.38 * i_tilt / (eff_dt * eff_dt))
            k_d = min(self.cfg.weight_kg * 0.72, 0.58 * i_tilt / eff_dt)
            self.body.applyTorque(
                Vec3(
                    tilt_axis.x * k_p - ang_vel.x * k_d + wt_torque.x,
                    tilt_axis.y * k_p - ang_vel.y * k_d + wt_torque.y,
                    0.0,
                )
            )
            # Clamp spurious upward launch velocity so wedge clashes push horizontally instead of jumping
            if vel.z > 0.22:
                self.body.setLinearVelocity(Vec3(vel.x, vel.y, 0.22))

    def speed_mps(self) -> float:
        v = self.body.getLinearVelocity()
        return math.hypot(v.x, v.y)


class RoboSoccerPhysics:
    """Manages the 3D physics world, arena walls/goals, 200g ball, and both 4WD SoccerBots."""

    def __init__(self, parent: NodePath, cfg_a: BotConfig, cfg_b: BotConfig) -> None:
        self.parent = parent.attachNewNode("physics_root")
        self.world = BulletWorld()
        self.world.setGravity(Vec3(0.0, 0.0, -9.81))

        self.arena_bodies: List[BulletRigidBodyNode] = []
        self.wall_normals: List[Tuple[BulletRigidBodyNode, Vec3]] = []
        self._build_arena_colliders()

        self.ball_body, self.ball_np = self._build_ball()
        self.bots: List[BotPhysicsState] = [
            BotPhysicsState(TEAM_A, cfg_a, self.world, self.parent),
            BotPhysicsState(TEAM_B, cfg_b, self.world, self.parent),
        ]

        self._rear_foul_cd: List[float] = [0.0, 0.0]
        self._damage_cd: float = 0.0
        self._recoil_cd: float = 0.0
        self._ball_spin_cd: float = 0.0
        self._pinch_cd: float = 0.0
        self.reset_kickoff()

    def _add_static_box(
        self,
        name: str,
        size: Tuple[float, float, float],
        pos: Tuple[float, float, float],
        friction: float = 0.35,
        restitution: float = 0.45,
        wall_inward_normal: Optional[Vec3] = None,
    ) -> BulletRigidBodyNode:
        node = BulletRigidBodyNode(name)
        node.addShape(BulletBoxShape(Vec3(size[0] * 0.5, size[1] * 0.5, size[2] * 0.5)))
        node.setMass(0.0)
        node.setFriction(friction)
        node.setRestitution(restitution)
        np = self.parent.attachNewNode(node)
        np.setPos(*pos)
        self.world.attachRigidBody(node)
        self.arena_bodies.append(node)
        if wall_inward_normal is not None:
            self.wall_normals.append((node, wall_inward_normal))
        return node

    def _build_arena_colliders(self) -> None:
        # Solid thick floor slab (top surface strictly at z = 0.0)
        self._add_static_box(
            "floor",
            (ARENA_LENGTH + GOAL_DEPTH * 2 + 0.6, ARENA_WIDTH + 0.6, 0.50),
            (0.0, 0.0, -0.25),
            friction=0.38,
            restitution=0.20,
        )

        wt = WALL_THICKNESS
        wh = WALL_HEIGHT + 0.04  # Extra lip height on collider so balls don't hop walls easily

        # North & South wooden boundary walls (low wood-vs-metal sliding friction, natural bounce)
        self._add_static_box(
            "wall_n",
            (ARENA_LENGTH + wt * 2, wt, wh),
            (0.0, ARENA_HALF_W + wt * 0.5, wh * 0.5),
            0.09,
            0.36,
            wall_inward_normal=Vec3(0.0, -1.0, 0.0),
        )
        self._add_static_box(
            "wall_s",
            (ARENA_LENGTH + wt * 2, wt, wh),
            (0.0, -(ARENA_HALF_W + wt * 0.5), wh * 0.5),
            0.09,
            0.36,
            wall_inward_normal=Vec3(0.0, 1.0, 0.0),
        )

        # West (-X) & East (+X) wooden end walls with strict 90-deg corners & 18" x 6" goal slots
        wing_len = ARENA_HALF_W - GOAL_HALF_W
        for tag, sign_x in (("w", -1.0), ("e", 1.0)):
            wx = sign_x * (ARENA_HALF_L + wt * 0.5)
            for y_sign in (-1.0, 1.0):
                wy = y_sign * (GOAL_HALF_W + wing_len * 0.5)
                self._add_static_box(
                    f"end_{tag}_{y_sign}",
                    (wt, wing_len, wh),
                    (wx, wy, wh * 0.5),
                    0.09,
                    0.36,
                    wall_inward_normal=Vec3(-sign_x, 0.0, 0.0),
                )

            # Goal crossbar collider above 6 inches
            self._add_static_box(
                f"crossbar_{tag}",
                (wt, GOAL_WIDTH + 0.06, 0.14),
                (wx, 0.0, GOAL_HEIGHT + 0.07),
                0.25,
                0.45,
            )

            # Recessed goal box colliders (soft low-restitution net back, two sides, roof)
            g_back_x = sign_x * (ARENA_HALF_L + GOAL_DEPTH + 0.05)
            self._add_static_box(f"gback_{tag}", (0.10, GOAL_WIDTH + 0.12, GOAL_HEIGHT + 0.10), (g_back_x, 0.0, (GOAL_HEIGHT + 0.10) * 0.5), 0.55, 0.04)
            g_cx = sign_x * (ARENA_HALF_L + GOAL_DEPTH * 0.5)
            for y_sign in (-1.0, 1.0):
                self._add_static_box(
                    f"gside_{tag}_{y_sign}",
                    (GOAL_DEPTH + 0.06, 0.08, GOAL_HEIGHT + 0.10),
                    (g_cx, y_sign * (GOAL_HALF_W + 0.04), (GOAL_HEIGHT + 0.10) * 0.5),
                    0.45,
                    0.08,
                )
            self._add_static_box(
                f"groof_{tag}",
                (GOAL_DEPTH + 0.08, GOAL_WIDTH + 0.12, 0.06),
                (g_cx, 0.0, GOAL_HEIGHT + 0.03),
                0.30,
                0.25,
            )

    def _build_ball(self) -> Tuple[BulletRigidBodyNode, NodePath]:
        node = BulletRigidBodyNode("soccer_ball")
        node.addShape(BulletSphereShape(BALL_RADIUS))
        node.setMass(BALL_MASS)
        node.setFriction(0.32)
        node.setRestitution(0.40)
        node.setLinearDamping(0.20)
        node.setAngularDamping(0.30)
        node.setDeactivationEnabled(False)
        node.setCcdMotionThreshold(0.008)
        node.setCcdSweptSphereRadius(BALL_RADIUS * 0.72)
        np = self.parent.attachNewNode(node)
        np.setPos(0.0, 0.0, BALL_RADIUS + 0.004)
        self.world.attachRigidBody(node)
        return node, np

    def reset_kickoff(self) -> None:
        """Place both bots on their starting marks and ball at center circle."""
        self.bots[TEAM_A].reset_pose(Point3(-START_OFFSET_X, 0.0, 0.035), 0.0)
        self.bots[TEAM_B].reset_pose(Point3(START_OFFSET_X, 0.0, 0.035), 180.0)
        self.reset_ball_center()

    def reset_ball_center(self) -> None:
        self.ball_np.setPos(0.0, 0.0, BALL_RADIUS + 0.005)
        self.ball_np.setHpr(0.0, 0.0, 0.0)
        self.ball_body.setLinearVelocity(Vec3(0, 0, 0))
        self.ball_body.setAngularVelocity(Vec3(0, 0, 0))
        self.ball_body.clearForces()

    def reset_single_bot(self, team: int) -> None:
        """Reset one bot cleanly back to its starting mark (Free Reset / Repair Resume)."""
        sx = -START_OFFSET_X if team == TEAM_A else START_OFFSET_X
        hdg = 0.0 if team == TEAM_A else 180.0
        # Avoid overlapping opponent if opponent sits on our mark
        opp = self.bots[1 - team]
        op = opp.np.getPos()
        sy = 0.0
        if math.hypot(op.x - sx, op.y - sy) < 0.30:
            sy = 0.35 if op.y <= 0 else -0.35
        self.bots[team].reset_pose(Point3(sx, sy, 0.035), hdg)

    def step(
        self,
        dt: float,
        cmds: Tuple[Tuple[float, float], Tuple[float, float]],
        drain_battery: bool = True,
        apply_damage: bool = True,
    ) -> CollisionReport:
        """Advance 3D physics and evaluate collisions, damage, fouls, and goals."""
        dt = min(dt, 0.05)
        self._rear_foul_cd[0] = max(0.0, self._rear_foul_cd[0] - dt)
        self._rear_foul_cd[1] = max(0.0, self._rear_foul_cd[1] - dt)
        self._damage_cd = max(0.0, self._damage_cd - dt)
        self._recoil_cd = max(0.0, self._recoil_cd - dt)
        self._ball_spin_cd = max(0.0, self._ball_spin_cd - dt)
        self._pinch_cd = max(0.0, self._pinch_cd - dt)

        # Snapshot pre-step velocities for clean impact-speed evaluation
        pre_vel_a = Vec3(self.bots[TEAM_A].body.getLinearVelocity())
        pre_vel_b = Vec3(self.bots[TEAM_B].body.getLinearVelocity())
        pre_ball_v = Vec3(self.ball_body.getLinearVelocity())

        # Apply 4WD motor forces & lateral tire grip
        self.bots[TEAM_A].apply_drive(cmds[TEAM_A][0], cmds[TEAM_A][1], dt, drain_battery=drain_battery)
        self.bots[TEAM_B].apply_drive(cmds[TEAM_B][0], cmds[TEAM_B][1], dt, drain_battery=drain_battery)

        # Subtle Magnus side-curve force from ball Z-spin (English)
        b_vel = self.ball_body.getLinearVelocity()
        b_ang = self.ball_body.getAngularVelocity()
        if abs(b_ang.z) > 0.8 and math.hypot(b_vel.x, b_vel.y) > 0.25:
            # F_magnus perpendicular to horizontal velocity proportional to omega_z x v
            fx = -b_ang.z * b_vel.y * 0.012
            fy = b_ang.z * b_vel.x * 0.012
            self.ball_body.applyCentralForce(Vec3(fx, fy, 0.0))

        self.world.doPhysics(dt, PHYSICS_MAX_SUBSTEPS, PHYSICS_FIXED_DT)

        # Prevent violent single-frame pitch/roll somersaults on crossbar clips or low-FPS steps
        for bot in self.bots:
            if bot.up_vec().z > 0.45:
                av = bot.body.getAngularVelocity()
                if abs(av.x) > 6.5 or abs(av.y) > 6.5:
                    bot.body.setAngularVelocity(
                        Vec3(
                            max(-6.5, min(6.5, av.x)),
                            max(-6.5, min(6.5, av.y)),
                            av.z,
                        )
                    )

        # Keep ball velocity bounded & mostly grounded (matches low-bounce competition ball)
        bv = self.ball_body.getLinearVelocity()
        if bv.z > 0.98:
            self.ball_body.setLinearVelocity(Vec3(bv.x, bv.y, 0.98))
            bv = self.ball_body.getLinearVelocity()

        # Soft goal-net mesh absorption: deaden ball energy inside the recessed goal pocket
        bp_now = self.ball_np.getPos()
        if abs(bp_now.x) > ARENA_HALF_L + BALL_RADIUS * 0.65 and abs(bp_now.y) <= GOAL_HALF_W + 0.05:
            net_damp = max(0.25, 1.0 - 7.5 * dt)
            self.ball_body.setLinearVelocity(Vec3(bv.x * net_damp, bv.y * net_damp, bv.z * net_damp))
            ba_now = self.ball_body.getAngularVelocity()
            self.ball_body.setAngularVelocity(ba_now * net_damp)

        if bp_now.z > 0.35 or abs(bp_now.x) > ARENA_HALF_L + GOAL_DEPTH + 0.3 or abs(bp_now.y) > ARENA_HALF_W + 0.3:
            self.reset_ball_center()

        report = CollisionReport()
        report.bot_drift_intensity = [self.bots[TEAM_A].drift_intensity, self.bots[TEAM_B].drift_intensity]
        report.bot_overheat = [
            max(0.0, min(1.0, (self.bots[TEAM_A].motor_temp_c - 78.0) / 27.0)),
            max(0.0, min(1.0, (self.bots[TEAM_B].motor_temp_c - 78.0) / 27.0)),
        ]
        self._analyze_contacts(report, pre_vel_a, pre_vel_b, pre_ball_v, dt, apply_damage)
        self._check_goals(report)
        return report

    def _analyze_contacts(
        self,
        report: CollisionReport,
        pre_vel_a: Vec3,
        pre_vel_b: Vec3,
        pre_ball_v: Vec3,
        dt: float,
        apply_damage: bool,
    ) -> None:
        bot_a = self.bots[TEAM_A]
        bot_b = self.bots[TEAM_B]

        # 1. Bot-vs-Bot contact check (material recoil, off-center spin-outs, spark point, rear-hit fouls)
        res_bb = self.world.contactTestPair(bot_a.body, bot_b.body)
        if res_bb.getNumContacts() > 0:
            report.bots_in_contact = True
            rel_v = pre_vel_a - pre_vel_b
            to_b = bot_b.np.getPos() - bot_a.np.getPos()
            to_b.z = 0.0
            dist = to_b.length()
            if dist > 1e-4:
                n_ab = to_b / dist  # Unit vector from A toward B
                closing = rel_v.dot(n_ab)
                impact_spd = max(0.0, closing)
                report.bot_collision_speed = impact_spd

                # Exact 3D contact point & material flags for metal sparks / clang audio
                try:
                    mp = res_bb.getContact(0).getManifoldPoint()
                    c_pt = Point3(mp.getPositionWorldOnA())
                except Exception:
                    c_pt = Point3((bot_a.np.getPos() + bot_b.np.getPos()) * 0.5)
                report.bot_impact_pos = Point3(c_pt.x, c_pt.y, max(0.025, c_pt.z))
                a_metal = bot_a.perf["is_metal"] > 0.5
                b_metal = bot_b.perf["is_metal"] > 0.5
                report.bot_impact_is_metal = a_metal or b_metal
                report.bot_impact_both_metal = a_metal and b_metal

                # Realistic mass-ratio elastic-inelastic recoil + off-center angular spin-out impulse
                if impact_spd > 0.55 and self._recoil_cd <= 0.0:
                    self._recoil_cd = 0.14
                    m_a, m_b = bot_a.cfg.weight_kg, bot_b.cfg.weight_kg
                    e_comb = math.sqrt(bot_a.perf["restitution"] * bot_b.perf["restitution"])
                    # Reduced mass impulse along collision normal
                    j_mag = (0.38 * e_comb * impact_spd) / ((1.0 / m_a) + (1.0 / m_b))
                    j_vec = n_ab * j_mag
                    bot_a.body.applyCentralImpulse(-j_vec)
                    bot_b.body.applyCentralImpulse(j_vec)

                    # Off-center glancing torque (r x J around Z) spins out clipped corners realistically
                    ra = c_pt - bot_a.np.getPos()
                    rb = c_pt - bot_b.np.getPos()
                    tau_az = (ra.x * (-j_vec.y) - ra.y * (-j_vec.x)) * 0.65
                    tau_bz = (rb.x * j_vec.y - rb.y * j_vec.x) * 0.65
                    bot_a.body.applyTorqueImpulse(Vec3(0.0, 0.0, max(-0.55, min(0.55, tau_az))))
                    bot_b.body.applyTorqueImpulse(Vec3(0.0, 0.0, max(-0.55, min(0.55, tau_bz))))

                # Check rear-hit foul ("Hitting the bot from the back counts as a foul")
                fwd_a = bot_a.forward_vec()
                fwd_b = bot_b.forward_vec()
                fwd_a.z = 0.0
                fwd_b.z = 0.0
                if fwd_a.lengthSquared() > 1e-4:
                    fwd_a.normalize()
                if fwd_b.lengthSquared() > 1e-4:
                    fwd_b.normalize()

                # Wedge-on-Wedge Under-Scoop & Ground-Clearance Duel:
                # A lower front wedge gets underneath a higher opponent's lip/side, tilting its wheels
                # slightly off the plywood so it loses traction without launching it over the bot.
                clear_a = bot_a.effective_clearance_cm()
                clear_b = bot_b.effective_clearance_cm()
                for scooper, victim, s_fwd, v_fwd, dir_sv, s_clear, v_clear, pre_vs in (
                    (bot_a, bot_b, fwd_a, fwd_b, n_ab, clear_a, clear_b, pre_vel_a),
                    (bot_b, bot_a, fwd_b, fwd_a, -n_ab, clear_b, clear_a, pre_vel_b),
                ):
                    front_align = s_fwd.dot(dir_sv)
                    if front_align < 0.52:
                        continue
                    pushing = (pre_vs.dot(dir_sv) > 0.10) or (0.5 * (scooper.last_cmd_l + scooper.last_cmd_r) > 0.20)
                    if not pushing:
                        continue
                    # Side-hits on an opponent's flank also allow low wedges to scoop underneath the chassis
                    is_flank_hit = abs(v_fwd.dot(dir_sv)) < 0.45
                    clear_adv = (v_clear - s_clear) + (0.45 if is_flank_hit and s_clear <= 1.25 else 0.0)
                    scoop_pwr = scooper.wedge_scoop_power()
                    if clear_adv >= 0.22 and scoop_pwr >= 0.35:
                        lift_str = max(0.25, min(1.0, (clear_adv - 0.10) / 1.35)) * scoop_pwr
                        victim.lift_fraction = max(victim.lift_fraction, min(1.0, lift_str * 0.92))
                        report.wedge_lift_victim = victim.team
                        # Controlled tilt torque lifting the contacted edge of the victim (axis = dir_sv x +Z)
                        tilt_axis = Vec3(dir_sv.y, -dir_sv.x, 0.0)
                        if victim.up_vec().z > 0.94:
                            v_inertia = victim.body.getInertia()
                            v_i_tilt = max(0.0015, min(float(v_inertia.x), float(v_inertia.y)))
                            tilt_mag = min(victim.cfg.weight_kg * 0.95 * lift_str, 0.16 * v_i_tilt / max(dt, 1.0 / 240.0))
                            victim.body.applyTorque(tilt_axis * tilt_mag)
                        # Tiny vertical unweighting so wheels visibly lose contact without ever jumping over
                        v_vel = victim.body.getLinearVelocity()
                        if victim.np.getZ() < victim.com_z + 0.018 and v_vel.z < 0.08:
                            victim.body.setLinearVelocity(Vec3(v_vel.x, v_vel.y, min(0.08, v_vel.z + 0.045 * lift_str)))

                a_behind_b = n_ab.dot(fwd_b) > 0.62 and fwd_a.dot(n_ab) > 0.45 and pre_vel_a.dot(n_ab) > 0.55
                b_behind_a = (-n_ab).dot(fwd_a) > 0.62 and fwd_b.dot(-n_ab) > 0.45 and pre_vel_b.dot(-n_ab) > 0.55

                offender: Optional[int] = None
                if a_behind_b and impact_spd >= REAR_FOUL_MIN_IMPACT_SPEED and self._rear_foul_cd[TEAM_A] <= 0.0:
                    offender = TEAM_A
                elif b_behind_a and impact_spd >= REAR_FOUL_MIN_IMPACT_SPEED and self._rear_foul_cd[TEAM_B] <= 0.0:
                    offender = TEAM_B

                # Structural damage from hard impacts
                if apply_damage and impact_spd > 0.95 and self._damage_cd <= 0.0:
                    self._damage_cd = 0.22
                    base_dmg = (impact_spd - 0.85) * 8.2
                    m_a, m_b = bot_a.cfg.weight_kg, bot_b.cfg.weight_kg
                    dmg_a = base_dmg * (m_b / (m_a + m_b)) * 1.45
                    dmg_b = base_dmg * (m_a / (m_a + m_b)) * 1.45
                    if offender == TEAM_A:
                        dmg_b *= 1.85
                        dmg_a *= 0.60
                    elif offender == TEAM_B:
                        dmg_a *= 1.85
                        dmg_b *= 0.60
                    bot_a.apply_localized_damage(c_pt, dmg_a, impact_spd)
                    bot_b.apply_localized_damage(c_pt, dmg_b, impact_spd)

                if offender is not None:
                    self._rear_foul_cd[offender] = REAR_FOUL_COOLDOWN_SEC
                    report.rear_foul_offender = offender
                    victim = self.bots[1 - offender]
                    if apply_damage and victim.integrity <= 0.01 and impact_spd >= RECKLESS_DQ_IMPACT_SPEED * 0.72:
                        report.rear_foul_reckless_dq = True

        # 2. Bot-Ball contacts (audio, 7s deadlock, AND off-center Z-spin English!)
        touch_a = self.world.contactTestPair(bot_a.body, self.ball_body).getNumContacts() > 0
        touch_b = self.world.contactTestPair(bot_b.body, self.ball_body).getNumContacts() > 0

        bp = self.ball_np.getPos()
        da = (bot_a.np.getPos() - bp).length()
        db = (bot_b.np.getPos() - bp).length()
        if (touch_a and touch_b) or (report.bots_in_contact and da < 0.28 and db < 0.28):
            report.both_pushing_ball = True

        # Corner-vertex rattle/flick: if the 7cm ball is wedged motionless in the unreachable 90-deg corner
        # while a bot actively scrapes/spins right beside it, wall shock + bracket tip dislodges it inward.
        if (
            abs(bp.x) > ARENA_HALF_L - BALL_RADIUS - 0.05
            and abs(bp.y) > ARENA_HALF_W - BALL_RADIUS - 0.05
            and self.ball_body.getLinearVelocity().length() < 0.14
        ):
            for bot, dist_b in ((bot_a, da), (bot_b, db)):
                if dist_b < 0.26 and (bot.speed_mps() > 0.18 or abs(bot.body.getAngularVelocity().z) > 1.8):
                    in_x = -1.0 if bp.x > 0.0 else 1.0
                    in_y = -1.0 if bp.y > 0.0 else 1.0
                    self.ball_body.applyCentralForce(Vec3(in_x * 1.4, in_y * 1.4, 0.0))
                    break

        for touched, bot, pre_vb in ((touch_a, bot_a, pre_vel_a), (touch_b, bot_b, pre_vel_b)):
            if not touched:
                continue
            hit_spd = (pre_vb - pre_ball_v).length()
            report.ball_hit_speed = max(report.ball_hit_speed, hit_spd)
            if hit_spd > 0.35 and self._ball_spin_cd <= 0.0:
                self._ball_spin_cd = 0.06
                # Off-center wedge/bracket contact imparts Z-axis side-spin (English) onto the ball
                fwd = bot.forward_vec()
                fwd_h = Vec3(fwd.x, fwd.y, 0.0)
                if fwd_h.lengthSquared() > 1e-4:
                    fwd_h.normalize()
                left = Vec3(-fwd_h.y, fwd_h.x, 0.0)
                lat_off = (bp - bot.np.getPos()).dot(left)
                bot_yaw = bot.body.getAngularVelocity().z
                spin_kick = (-lat_off * hit_spd * 58.0) + (bot_yaw * 2.2)
                cur_ang = self.ball_body.getAngularVelocity()
                new_z = max(-22.0, min(22.0, cur_ang.z + spin_kick))

                # Wedge loft & topspin/backspin: sloped wedges chip fast balls slightly airborne with backspin,
                # while blunt/tall bumpers impart mild topspin roll.
                new_ax, new_ay = cur_ang.x, cur_ang.y
                if hit_spd > 1.15 and pre_vb.dot(fwd_h) > 0.75:
                    if bot.cfg.bracket_shape in ("wedge", "v_scoop"):
                        loft_scale = 1.0 if bot.cfg.bracket_shape == "wedge" else 0.72
                        loft_vz = min(0.92, (0.48 + (hit_spd - 1.15) * 0.34) * loft_scale)
                        cur_bv = self.ball_body.getLinearVelocity()
                        if cur_bv.z < loft_vz:
                            self.ball_body.setLinearVelocity(Vec3(cur_bv.x, cur_bv.y, loft_vz))
                        # Backspin around horizontal left axis (-left * spin)
                        bs = min(14.0, hit_spd * 3.8 * loft_scale)
                        new_ax -= left.x * bs
                        new_ay -= left.y * bs
                    else:
                        # Topspin around +left axis
                        ts = min(10.0, hit_spd * 2.4)
                        new_ax += left.x * ts
                        new_ay += left.y * ts

                self.ball_body.setAngularVelocity(
                    Vec3(
                        max(-24.0, min(24.0, new_ax)),
                        max(-24.0, min(24.0, new_ay)),
                        new_z,
                    )
                )

        # 2a. Pinch-Shots! (Squeezing the ball between two bots OR between a bot and a wooden wall)
        if self._pinch_cd <= 0.0:
            # Bot-vs-Bot pinch shot
            if touch_a and touch_b:
                ab_vec = bot_b.np.getPos() - bot_a.np.getPos()
                ab_vec.z = 0.0
                ab_len = ab_vec.length()
                if ab_len > 1e-4:
                    ab_dir = ab_vec / ab_len
                    closing_ab = (pre_vel_a - pre_vel_b).dot(ab_dir)
                    if closing_ab > 0.75:
                        self._pinch_cd = 0.24
                        perp = Vec3(-ab_dir.y, ab_dir.x, 0.0)
                        mid = (bot_a.np.getPos() + bot_b.np.getPos()) * 0.5
                        side_sign = 1.0 if (bp - mid).dot(perp) >= 0.0 else -1.0
                        pinch_dir = perp * side_sign
                        pop_spd = min(4.2, 1.55 + closing_ab * 0.95)
                        cur_bv = self.ball_body.getLinearVelocity()
                        self.ball_body.setLinearVelocity(
                            Vec3(
                                cur_bv.x * 0.35 + pinch_dir.x * pop_spd,
                                cur_bv.y * 0.35 + pinch_dir.y * pop_spd,
                                min(0.45, max(cur_bv.z, 0.22)),
                            )
                        )
                        report.pinch_shot_speed = pop_spd

        # 2b. Ball spin-coupled wooden wall rebound + Bot-Wall Pinch-Shot (strict 90-deg corners preserved!)
        b_post_v = self.ball_body.getLinearVelocity()
        b_ang = self.ball_body.getAngularVelocity()
        ball_wall_normals: List[Vec3] = []
        if abs(bp.y) > ARENA_HALF_W - BALL_RADIUS - 0.012:
            ball_wall_normals.append(Vec3(0.0, -1.0 if bp.y > 0 else 1.0, 0.0))
        if abs(bp.x) > ARENA_HALF_L - BALL_RADIUS - 0.012 and abs(bp.y) > GOAL_HALF_W:
            ball_wall_normals.append(Vec3(-1.0 if bp.x > 0 else 1.0, 0.0, 0.0))
        if ball_wall_normals:
            avg_n = Vec3(0.0, 0.0, 0.0)
            for wn in ball_wall_normals:
                avg_n += wn
            if avg_n.lengthSquared() > 1e-4:
                avg_n.normalize()
                tang = Vec3(-avg_n.y, avg_n.x, 0.0)
                # Bot-Wall pinch shot: bot squeezing ball into wooden wall at an angle pops it rapidly along wall
                if self._pinch_cd <= 0.0:
                    for touched, bot, pre_vb in ((touch_a, bot_a, pre_vel_a), (touch_b, bot_b, pre_vel_b)):
                        if not touched:
                            continue
                        into_w = pre_vb.dot(-avg_n)
                        along_w = pre_vb.dot(tang)
                        if into_w > 0.55 and abs(along_w) > 0.22:
                            self._pinch_cd = 0.24
                            esc_sign = 1.0 if along_w >= 0.0 else -1.0
                            pop_spd = min(4.4, 1.50 + into_w * 0.85 + abs(along_w) * 0.55)
                            esc_dir = tang * (0.90 * esc_sign) + avg_n * 0.30
                            esc_dir.normalize()
                            self.ball_body.setLinearVelocity(
                                Vec3(esc_dir.x * pop_spd, esc_dir.y * pop_spd, min(0.35, max(b_post_v.z, 0.14)))
                            )
                            b_post_v = self.ball_body.getLinearVelocity()
                            report.pinch_shot_speed = pop_spd
                            break

                dv_ball = (pre_ball_v - b_post_v).length()
                if dv_ball > 0.35:
                    report.ball_wall_hit_speed = dv_ball
                    # Convert part of ball Z-spin into tangential kick off the wooden wall(s)
                    kick = b_ang.z * BALL_RADIUS * 0.55
                    self.ball_body.setLinearVelocity(b_post_v + tang * kick)
                    self.ball_body.setAngularVelocity(Vec3(b_ang.x, b_ang.y, b_ang.z * 0.55))

        # 2c. Spin-coupled floor bounce (topspin kicks forward on landing, backspin checks/brakes)
        if bp.z <= BALL_RADIUS + 0.012 and pre_ball_v.z < -0.18:
            b_cur = self.ball_body.getLinearVelocity()
            b_sp = self.ball_body.getAngularVelocity()
            # Surface contact velocity due to horizontal spin: omega x r_down where r_down = (0, 0, -R)
            # (wx, wy, wz) x (0, 0, -R) = (-wy * R, wx * R, 0)
            kick_x = -b_sp.y * BALL_RADIUS * 0.42
            kick_y = b_sp.x * BALL_RADIUS * 0.42
            self.ball_body.setLinearVelocity(Vec3(b_cur.x + kick_x, b_cur.y + kick_y, b_cur.z))
            self.ball_body.setAngularVelocity(Vec3(b_sp.x * 0.72, b_sp.y * 0.72, b_sp.z))

        # 3. Exact Metal-on-Wood Wall Sliding, Glancing Deflection, & Hard Wall Thuds
        for idx, bot in enumerate(self.bots):
            pre_v = pre_vel_a if idx == 0 else pre_vel_b
            post_v = bot.body.getLinearVelocity()

            # Exact 3D contact test against every wooden boundary wall (detects wedge tips, flanks & corners!)
            touching_normals: List[Vec3] = []
            for wall_body, inward_n in self.wall_normals:
                if self.world.contactTestPair(bot.body, wall_body).getNumContacts() > 0:
                    touching_normals.append(inward_n)

            bot.wall_contact_active = len(touching_normals) > 0
            if len(touching_normals) == 1:
                wall_n = touching_normals[0]
                tang = Vec3(-wall_n.y, wall_n.x, 0.0)
                pre_vn = pre_v.dot(-wall_n)       # Speed approaching wall (>0 = slamming into wall)
                pre_vt = pre_v.dot(tang)          # Tangential speed along wooden wall
                post_vt = post_v.dot(tang)
                post_vn = post_v.dot(wall_n)      # Rebound speed away from wall

                # Preserve metal-on-wood tangential glide when hitting at a glancing angle instead of snagging dead!
                mu_wall = bot.perf["wall_friction"]
                if abs(pre_vt) > 0.18:
                    target_vt = pre_vt * max(0.70, 1.0 - mu_wall * 1.45 * dt * 12.0)
                    if abs(post_vt) < abs(target_vt) and (post_vt * pre_vt >= -0.05):
                        blended_vt = post_vt + (target_vt - post_vt) * 0.58
                        # Natural crisp rebound away from wood proportional to material restitution
                        rebound_vn = max(post_vn, pre_vn * bot.perf["restitution"] * 0.55) if pre_vn > 0.35 else post_vn
                        new_v = tang * blended_vt + wall_n * rebound_vn + Vec3(0.0, 0.0, post_v.z)
                        bot.body.setLinearVelocity(new_v)
                        post_vt = blended_vt

                # Glancing deflection yaw torque: metal nose hitting wood at an oblique angle aligns smoothly along the wall
                fwd = bot.forward_vec()
                fwd_h = Vec3(fwd.x, fwd.y, 0.0)
                if fwd_h.lengthSquared() > 1e-4:
                    fwd_h.normalize()
                    into_wall = fwd_h.dot(-wall_n)
                    along_wall = fwd_h.dot(tang)
                    if 0.08 < into_wall < 0.90 and abs(along_wall) > 0.12:
                        # Rotate nose cleanly away from wall toward tangential glide direction (metal glancing off wood)
                        desired_tang = tang if along_wall >= 0 else -tang
                        cross_z = fwd_h.x * desired_tang.y - fwd_h.y * desired_tang.x
                        deflect_torque = cross_z * bot.cfg.weight_kg * (5.2 + 2.5 * abs(pre_vt))
                        bot.body.applyTorque(Vec3(0.0, 0.0, deflect_torque))
                        # Project forward drive along wooden boundary minus material sliding friction
                        glide_boost = (1.0 - mu_wall * 2.5) * bot.cfg.weight_kg * 5.6 * (along_wall * along_wall)
                        bot.body.applyCentralForce(desired_tang * glide_boost)
                    elif abs(into_wall) <= 0.18 and abs(post_vt) > 0.25:
                        # Exposed outer rubber tires scrubbing parallel against the wooden wall add mild rubber drag
                        rubber_drag = -math.copysign(1.0, post_vt) * bot.cfg.weight_kg * (1.1 + 1.4 * bot.cfg.tire_grip)
                        bot.body.applyCentralForce(tang * rubber_drag)

                # Record sliding speed for continuous wood-scrape sound
                report.wall_slide_speeds[idx] = abs(post_vt)

                # Hard normal wall slam -> wooden thud audio + minor structural wear
                normal_dv = max(0.0, pre_vn + max(0.0, post_vn))
                if normal_dv > 0.55:
                    report.wall_hit_speeds[idx] = normal_dv
                    if apply_damage and normal_dv > 1.55:
                        bot.integrity = max(0.0, bot.integrity - (normal_dv - 1.45) * 3.0)
            elif len(touching_normals) >= 2:
                # Bot is touching two walls in a 90-degree corner: deflect nose gently away from vertex,
                # never boosting deeper into the perpendicular wall.
                corner_n = Vec3(0.0, 0.0, 0.0)
                for wn in touching_normals:
                    corner_n += wn
                if corner_n.lengthSquared() > 1e-4:
                    corner_n.normalize()
                    pre_vn = pre_v.dot(-corner_n)
                    post_vn = post_v.dot(corner_n)
                    # Gentle corner unpinning torque when nose is driven straight into the 90-deg vertex
                    fwd = bot.forward_vec()
                    fwd_h = Vec3(fwd.x, fwd.y, 0.0)
                    if fwd_h.lengthSquared() > 1e-4:
                        fwd_h.normalize()
                        into_corner = fwd_h.dot(-corner_n)
                        if into_corner > 0.25:
                            cross_z = fwd_h.x * corner_n.y - fwd_h.y * corner_n.x
                            spin_sign = 1.0 if cross_z >= 0.0 else -1.0
                            bot.body.applyTorque(Vec3(0.0, 0.0, spin_sign * bot.cfg.weight_kg * 3.4))
                    normal_dv = max(0.0, pre_vn + max(0.0, post_vn))
                    if normal_dv > 0.55:
                        report.wall_hit_speeds[idx] = normal_dv
                        if apply_damage and normal_dv > 1.55:
                            bot.integrity = max(0.0, bot.integrity - (normal_dv - 1.45) * 3.0)

    def _check_goals(self, report: CollisionReport) -> None:
        bp = self.ball_np.getPos()
        if abs(bp.y) <= GOAL_HALF_W + BALL_RADIUS * 0.35 and bp.z <= GOAL_HEIGHT + BALL_RADIUS:
            # Crossed East (+X) goal line -> Team A scores!
            if bp.x > ARENA_HALF_L + BALL_RADIUS * 0.55:
                report.goal_scored_by = TEAM_A
            # Crossed West (-X) goal line -> Team B scores!
            elif bp.x < -(ARENA_HALF_L + BALL_RADIUS * 0.55):
                report.goal_scored_by = TEAM_B

    def cleanup(self) -> None:
        for bot in self.bots:
            self.world.removeRigidBody(bot.body)
        self.world.removeRigidBody(self.ball_body)
        for ab in self.arena_bodies:
            self.world.removeRigidBody(ab)
        self.parent.removeNode()
