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
    """Events generated during a physics frame for referee, damage, and audio."""

    bot_collision_speed: float = 0.0
    ball_hit_speed: float = 0.0
    wall_hit_speeds: List[float] = field(default_factory=lambda: [0.0, 0.0])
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
        self.damage_wobble_phase: float = 0.0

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

        # Main chassis + 4-wheel flat contact footprint (lowest point is strictly local z = -com_z)
        self.body.addShape(
            BulletBoxShape(Vec3(eff_L * 0.5, W * 0.5, body_h * 0.5)),
            TransformState.makePos(Point3(body_cx, 0.0, body_center_z)),
        )

        # Front bracket physical colliders — reflect user ground clearance while staying >= +0.005m above floor plane
        front_x = L * 0.5
        b_len = cfg.bracket_length_cm * CM_TO_M
        prot = cfg.bracket_depth_cm * CM_TO_M
        bh = cfg.bracket_height_cm * CM_TO_M
        pocket_d = cfg.pocket_depth_cm * CM_TO_M
        flare_deg = max(0.0, cfg.bracket_angle_deg - 90.0)
        flare_rad = math.radians(flare_deg)
        clearance_m = max(0.005, cfg.bracket_clearance_cm * CM_TO_M)
        bracket_z_bot = clearance_m - self.com_z
        bz = bracket_z_bot + bh * 0.5

        if cfg.bracket_shape == "wedge":
            # Level Low Flat Wedge with carved inward ball-holding pocket (no nose-up jump over opponents!)
            w_span = min(W, max(0.135, b_len))
            tip_x = front_x + prot
            pocket_half_w = min(w_span * 0.34, 0.049)
            cheek_w = max(0.022, w_span * 0.5 - pocket_half_w)
            z_top = bracket_z_bot + bh
            # Vertical low leading bumper lip (1.6 cm) prevents vaulting/jumping over opponents while staying sloped above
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
                # Left (+Y) & Right (-Y) wedge cheeks flanking the recessed inward ball pocket
                for sy in (-1.0, 1.0):
                    y_in = sy * pocket_half_w
                    y_out = sy * (pocket_half_w + cheek_w)
                    ymin, ymax = min(y_in, y_out), max(y_in, y_out)
                    hull = BulletConvexHullShape()
                    hull.setMargin(0.002)
                    for pt in (
                        Point3(cheek_back_x, ymin, bracket_z_bot),
                        Point3(cheek_back_x, ymax, bracket_z_bot),
                        Point3(cheek_back_x, ymin, z_top),
                        Point3(cheek_back_x, ymax, z_top),
                        Point3(tip_x, ymin, bracket_z_bot),
                        Point3(tip_x, ymax, bracket_z_bot),
                        Point3(tip_x, ymin, z_lip),
                        Point3(tip_x, ymax, z_lip),
                    ):
                        hull.addPoint(pt)
                    self.body.addShape(hull)

                # Recessed vertical inner pocket backstop wall (cradles & pushes 7cm ball cleanly forward!)
                back_h = max(0.024, bh * 0.88)
                self.body.addShape(
                    BulletBoxShape(Vec3(0.008, pocket_half_w + 0.004, back_h * 0.5)),
                    TransformState.makePos(Point3(pocket_back_x - 0.004, 0.0, bracket_z_bot + back_h * 0.5)),
                )

        elif cfg.bracket_shape == "u_cradle":
            mouth_half = min(W * 0.44, max(0.050, b_len * 0.36))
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
            eff_flare = max(18.0, flare_deg)
            rad = math.radians(eff_flare)
            self.body.addShape(
                BulletBoxShape(Vec3(0.009, 0.038, bh * 0.5)),
                TransformState.makePos(Point3(front_x + 0.008, 0.0, bz)),
            )
            for sy in (-1.0, 1.0):
                cx = front_x + 0.010 + math.cos(rad) * (wing_len * 0.5)
                cy = sy * (0.036 + math.sin(rad) * (wing_len * 0.5))
                ts = TransformState.makePosHpr(Point3(cx, cy, bz), Vec3(sy * eff_flare, 0, 0))
                self.body.addShape(BulletBoxShape(Vec3(wing_len * 0.5, 0.008, bh * 0.5)), ts)

        else:
            # Heavy reinforced bumper (supports inward ball pocket too!)
            span = min(W + 0.01, max(0.14, b_len))
            if pocket_d > 0.005:
                pocket_half_w = min(span * 0.34, 0.048)
                side_w = max(0.022, span * 0.5 - pocket_half_w)
                for sy in (-1.0, 1.0):
                    cy = sy * (pocket_half_w + side_w * 0.5)
                    self.body.addShape(
                        BulletBoxShape(Vec3(prot * 0.5, side_w * 0.5, bh * 0.5)),
                        TransformState.makePos(Point3(front_x + prot * 0.5, cy, bz)),
                    )
                self.body.addShape(
                    BulletBoxShape(Vec3(0.008, pocket_half_w + 0.004, bh * 0.5)),
                    TransformState.makePos(Point3(front_x + prot - pocket_d, 0.0, bz)),
                )
            else:
                self.body.addShape(
                    BulletBoxShape(Vec3(prot * 0.5, span * 0.5, bh * 0.5)),
                    TransformState.makePos(Point3(front_x + prot * 0.5, 0.0, bz)),
                )

        self.body.setMass(cfg.weight_kg)
        self.body.setFriction(0.16)
        self.body.setRestitution(0.20)
        self.body.setLinearDamping(0.22)
        self.body.setAngularDamping(0.62)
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

    def full_service(self) -> None:
        """Free halftime maintenance: restore 100% integrity & fresh battery."""
        self.integrity = self.max_integrity
        self.battery_pct = 100.0
        self.live_voltage = self.cfg.voltage_v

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
        """Apply 4WD differential-drive forces, tire lateral grip, and battery drain."""
        left_cmd = max(-1.0, min(1.0, left_cmd))
        right_cmd = max(-1.0, min(1.0, right_cmd))
        self.last_cmd_l = left_cmd
        self.last_cmd_r = right_cmd

        effort = 0.5 * (abs(left_cmd) + abs(right_cmd))

        # Battery voltage sag & drain
        if drain_battery and self.battery_pct > 0.0:
            drain = (0.04 + 0.96 * effort) * self.perf["battery_drain_rate"] * 100.0 * dt
            self.battery_pct = max(0.0, self.battery_pct - drain)

        batt_factor = 1.0
        if self.battery_pct <= 0.01:
            batt_factor = 0.0
            self.live_voltage = 0.0
        else:
            # Realistic LiPo discharge curve: stays strong then sags under 25%
            sag = 0.86 + 0.14 * min(1.0, self.battery_pct / 25.0)
            load_drop = 1.0 - 0.04 * effort
            self.live_voltage = self.cfg.voltage_v * sag * load_drop
            batt_factor = sag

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

        power = batt_factor * dmg_factor

        # Animate wheel rotation cleanly around Y-axle matching exact ground rolling + slip
        vel = self.body.getLinearVelocity()
        ang_z = self.body.getAngularVelocity().z
        fwd = self.forward_vec()
        fwd_speed = vel.dot(fwd)
        half_track = (self.cfg.chassis_width_cm * CM_TO_M) * 0.45
        wheel_r = (self.cfg.wheel_diameter_cm * 0.5) * CM_TO_M
        if self.is_grounded():
            v_l = fwd_speed - ang_z * half_track
            v_r = fwd_speed + ang_z * half_track
            cmd_v_l = left_cmd * self.perf["max_speed"] * power
            cmd_v_r = right_cmd * self.perf["max_speed"] * power
            self.wheel_spin_l += ((v_l + (cmd_v_l - v_l) * 0.25) / wheel_r) * dt
            self.wheel_spin_r += ((v_r + (cmd_v_r - v_r) * 0.25) / wheel_r) * dt
        else:
            self.wheel_spin_l += ((left_cmd * self.perf["max_speed"] * power) / wheel_r) * dt
            self.wheel_spin_r += ((right_cmd * self.perf["max_speed"] * power) / wheel_r) * dt

        if not self.is_grounded():
            return

        throttle = 0.5 * (left_cmd + right_cmd)
        steer = 0.5 * (right_cmd - left_cmd) + wobble  # +steer = CCW (+Z yaw / turn left)

        # Horizontal forward & lateral axes
        fwd_h = Vec3(fwd.x, fwd.y, 0.0)
        if fwd_h.lengthSquared() < 1e-6:
            return
        fwd_h.normalize()
        lat_h = Vec3(-fwd_h.y, fwd_h.x, 0.0)

        v_fwd = vel.dot(fwd_h)
        v_lat = vel.dot(lat_h)

        max_spd = self.perf["max_speed"] * max(0.15, power)
        drive_f = self.perf["drive_force"] * power

        # Longitudinal thrust with smooth motor torque curve (strong low-end torque, tapers near max_spd)
        if power > 0.0 and abs(throttle) > 0.02:
            target_v = throttle * max_spd
            dv = target_v - v_fwd
            thrust = max(-drive_f, min(drive_f, dv * self.cfg.weight_kg * 7.2))
            self.body.applyCentralForce(fwd_h * thrust)
        else:
            # Motor regenerative / gear braking when neutral
            brake = -v_fwd * self.cfg.weight_kg * 3.8
            self.body.applyCentralForce(fwd_h * brake)

        # Anisotropic lateral tire friction (resists sideways skidding proportional to tire_grip)
        lat_force = -v_lat * self.cfg.weight_kg * self.perf["lateral_grip"]
        max_lat = self.cfg.weight_kg * 9.81 * (0.70 + 0.75 * self.cfg.tire_grip)
        lat_force = max(-max_lat, min(max_lat, lat_force))
        self.body.applyCentralForce(lat_h * lat_force)

        # Skid-steer yaw torque
        ang_vel = self.body.getAngularVelocity()
        max_yaw_rate = (5.8 + 2.4 * ((self.cfg.voltage_v - 12.0) / 12.0)) * max(0.2, power)
        target_yaw = steer * max_yaw_rate
        yaw_torque = (target_yaw - ang_vel.z) * self.perf["turn_torque"] * 0.48
        yaw_torque = max(-self.perf["turn_torque"], min(self.perf["turn_torque"], yaw_torque))
        self.body.applyTorque(Vec3(0.0, 0.0, yaw_torque))

        # Strong level-ride pitch/roll stabilization so bots stay planted & never vault/jump over opponents
        up = self.up_vec()
        if up.z > 0.65:
            tilt_axis = up.cross(Vec3(0, 0, 1))
            self.body.applyTorque(tilt_axis * (self.cfg.weight_kg * 4.2))
            # Dampen horizontal pitch/roll angular velocity (X & Y axes) while preserving free Z-yaw
            self.body.applyTorque(Vec3(-ang_vel.x * self.cfg.weight_kg * 0.65, -ang_vel.y * self.cfg.weight_kg * 0.65, 0.0))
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
        self._build_arena_colliders()

        self.ball_body, self.ball_np = self._build_ball()
        self.bots: List[BotPhysicsState] = [
            BotPhysicsState(TEAM_A, cfg_a, self.world, self.parent),
            BotPhysicsState(TEAM_B, cfg_b, self.world, self.parent),
        ]

        self._rear_foul_cd: List[float] = [0.0, 0.0]
        self._damage_cd: float = 0.0
        self.reset_kickoff()

    def _add_static_box(
        self,
        name: str,
        size: Tuple[float, float, float],
        pos: Tuple[float, float, float],
        friction: float = 0.35,
        restitution: float = 0.45,
    ) -> None:
        node = BulletRigidBodyNode(name)
        node.addShape(BulletBoxShape(Vec3(size[0] * 0.5, size[1] * 0.5, size[2] * 0.5)))
        node.setMass(0.0)
        node.setFriction(friction)
        node.setRestitution(restitution)
        np = self.parent.attachNewNode(node)
        np.setPos(*pos)
        self.world.attachRigidBody(node)
        self.arena_bodies.append(node)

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

        # North & South walls
        self._add_static_box("wall_n", (ARENA_LENGTH + wt * 2, wt, wh), (0.0, ARENA_HALF_W + wt * 0.5, wh * 0.5), 0.25, 0.52)
        self._add_static_box("wall_s", (ARENA_LENGTH + wt * 2, wt, wh), (0.0, -(ARENA_HALF_W + wt * 0.5), wh * 0.5), 0.25, 0.52)

        # West (-X) & East (+X) end walls with 18" x 6" goal openings + recessed goal boxes
        wing_len = ARENA_HALF_W - GOAL_HALF_W
        for tag, sign_x in (("w", -1.0), ("e", 1.0)):
            wx = sign_x * (ARENA_HALF_L + wt * 0.5)
            for y_sign in (-1.0, 1.0):
                wy = y_sign * (GOAL_HALF_W + wing_len * 0.5)
                self._add_static_box(f"end_{tag}_{y_sign}", (wt, wing_len, wh), (wx, wy, wh * 0.5), 0.25, 0.52)

            # Goal crossbar collider above 6 inches
            self._add_static_box(
                f"crossbar_{tag}",
                (wt, GOAL_WIDTH + 0.06, 0.14),
                (wx, 0.0, GOAL_HEIGHT + 0.07),
                0.25,
                0.45,
            )

            # Recessed goal box colliders (back, two sides, roof)
            g_back_x = sign_x * (ARENA_HALF_L + GOAL_DEPTH + 0.05)
            self._add_static_box(f"gback_{tag}", (0.10, GOAL_WIDTH + 0.12, GOAL_HEIGHT + 0.10), (g_back_x, 0.0, (GOAL_HEIGHT + 0.10) * 0.5), 0.35, 0.18)
            g_cx = sign_x * (ARENA_HALF_L + GOAL_DEPTH * 0.5)
            for y_sign in (-1.0, 1.0):
                self._add_static_box(
                    f"gside_{tag}_{y_sign}",
                    (GOAL_DEPTH + 0.06, 0.08, GOAL_HEIGHT + 0.10),
                    (g_cx, y_sign * (GOAL_HALF_W + 0.04), (GOAL_HEIGHT + 0.10) * 0.5),
                    0.30,
                    0.25,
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

        # Snapshot pre-step velocities for clean impact-speed evaluation
        pre_vel_a = Vec3(self.bots[TEAM_A].body.getLinearVelocity())
        pre_vel_b = Vec3(self.bots[TEAM_B].body.getLinearVelocity())
        pre_ball_v = Vec3(self.ball_body.getLinearVelocity())

        # Apply 4WD motor forces & lateral tire grip
        self.bots[TEAM_A].apply_drive(cmds[TEAM_A][0], cmds[TEAM_A][1], dt, drain_battery=drain_battery)
        self.bots[TEAM_B].apply_drive(cmds[TEAM_B][0], cmds[TEAM_B][1], dt, drain_battery=drain_battery)

        self.world.doPhysics(dt, PHYSICS_MAX_SUBSTEPS, PHYSICS_FIXED_DT)

        # Keep ball velocity bounded & mostly grounded (matches video's low-bounce white ball)
        bv = self.ball_body.getLinearVelocity()
        if bv.z > 0.75:
            self.ball_body.setLinearVelocity(Vec3(bv.x, bv.y, 0.75))
        if self.ball_np.getZ() > 0.35 or abs(self.ball_np.getX()) > ARENA_HALF_L + GOAL_DEPTH + 0.3 or abs(self.ball_np.getY()) > ARENA_HALF_W + 0.3:
            self.reset_ball_center()

        report = CollisionReport()
        self._analyze_contacts(report, pre_vel_a, pre_vel_b, pre_ball_v, apply_damage)
        self._check_goals(report)
        return report

    def _analyze_contacts(
        self,
        report: CollisionReport,
        pre_vel_a: Vec3,
        pre_vel_b: Vec3,
        pre_ball_v: Vec3,
        apply_damage: bool,
    ) -> None:
        bot_a = self.bots[TEAM_A]
        bot_b = self.bots[TEAM_B]

        # 1. Bot-vs-Bot contact check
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

                # Check rear-hit foul ("Hitting the bot from the back counts as a foul")
                # Check if A hit B from behind, or B hit A from behind
                fwd_a = bot_a.forward_vec()
                fwd_b = bot_b.forward_vec()
                fwd_a.z = 0.0
                fwd_b.z = 0.0
                if fwd_a.lengthSquared() > 1e-4:
                    fwd_a.normalize()
                if fwd_b.lengthSquared() > 1e-4:
                    fwd_b.normalize()

                # A is behind B if vector B->A aligns with -fwd_b, i.e. n_ab aligns with +fwd_b
                a_behind_b = n_ab.dot(fwd_b) > 0.62 and fwd_a.dot(n_ab) > 0.45 and pre_vel_a.dot(n_ab) > 0.55
                # B is behind A if vector A->B aligns with -fwd_a, i.e. (-n_ab) aligns with +fwd_a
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
                    # Mass ratio transfers more shock to lighter bot
                    m_a, m_b = bot_a.cfg.weight_kg, bot_b.cfg.weight_kg
                    dmg_a = base_dmg * (m_b / (m_a + m_b)) * 1.45
                    dmg_b = base_dmg * (m_a / (m_a + m_b)) * 1.45
                    # Rear hits deal heavier damage to exposed rear battery/wiring
                    if offender == TEAM_A:
                        dmg_b *= 1.85
                        dmg_a *= 0.60
                    elif offender == TEAM_B:
                        dmg_a *= 1.85
                        dmg_b *= 0.60
                    bot_a.integrity = max(0.0, bot_a.integrity - dmg_a)
                    bot_b.integrity = max(0.0, bot_b.integrity - dmg_b)

                if offender is not None:
                    self._rear_foul_cd[offender] = REAR_FOUL_COOLDOWN_SEC
                    report.rear_foul_offender = offender
                    victim = self.bots[1 - offender]
                    # Page 10 DQ rule: reckless foul that permanently breaks opponent's structural integrity
                    if apply_damage and victim.integrity <= 0.01 and impact_spd >= RECKLESS_DQ_IMPACT_SPEED * 0.72:
                        report.rear_foul_reckless_dq = True

        # 2. Bot-Ball contacts (for audio & 7-second simultaneous ball fight deadlock!)
        touch_a = self.world.contactTestPair(bot_a.body, self.ball_body).getNumContacts() > 0
        touch_b = self.world.contactTestPair(bot_b.body, self.ball_body).getNumContacts() > 0

        # Also check proximity pinch around ball (brackets cradling ball against opponent)
        bp = self.ball_np.getPos()
        da = (bot_a.np.getPos() - bp).length()
        db = (bot_b.np.getPos() - bp).length()
        if (touch_a and touch_b) or (report.bots_in_contact and da < 0.24 and db < 0.24):
            report.both_pushing_ball = True

        if touch_a:
            report.ball_hit_speed = max(report.ball_hit_speed, (pre_vel_a - pre_ball_v).length())
        if touch_b:
            report.ball_hit_speed = max(report.ball_hit_speed, (pre_vel_b - pre_ball_v).length())

        # 3. Hard wall hits (minor structural wear + wall thud sound)
        for idx, bot in enumerate(self.bots):
            p = bot.np.getPos()
            near_wall = abs(p.x) > ARENA_HALF_L - 0.16 or abs(p.y) > ARENA_HALF_W - 0.16
            if near_wall:
                pre_v = pre_vel_a if idx == 0 else pre_vel_b
                post_v = bot.body.getLinearVelocity()
                dv = (pre_v - post_v).length()
                if dv > 0.65:
                    report.wall_hit_speeds[idx] = dv
                    if apply_damage and dv > 1.55:
                        bot.integrity = max(0.0, bot.integrity - (dv - 1.4) * 3.2)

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
