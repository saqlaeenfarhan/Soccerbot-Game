"""Lightweight 3D collision particle effects: metal impact sparks and tire drift/pinning dust puffs."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List

from panda3d.core import NodePath, Point3, TransparencyAttrib, Vec3

from .geometry import _create_box_node


@dataclass
class _Particle:
    np: NodePath
    vel: Vec3
    age: float
    lifetime: float
    kind: str  # "spark" | "dust"
    base_scale: float
    base_rgb: tuple


class CollisionFXManager:
    """Spawns glowing metal-on-metal sparks and soft rear-tire drift/pinning dust puffs."""

    MAX_PARTICLES = 72

    def __init__(self, parent: NodePath) -> None:
        self.root = parent.attachNewNode("collision_fx_root")
        self.particles: List[_Particle] = []
        self._rng = random.Random(2026)
        self._spark_geom = _create_box_node("spark_unit", 0.048, 0.011, 0.011)
        self._dust_geom = _create_box_node("dust_unit", 0.042, 0.042, 0.028)
        self._dust_cd: List[float] = [0.0, 0.0]

    def clear(self) -> None:
        for p in self.particles:
            p.np.removeNode()
        self.particles.clear()
        self._dust_cd = [0.0, 0.0]

    def spawn_sparks(self, pos: Point3, intensity: float = 1.0, both_metal: bool = True) -> None:
        """Emit hot glowing metallic sparks radially from an exact 3D impact point."""
        count = int((10 if both_metal else 6) * max(0.6, min(1.8, intensity)))
        for _ in range(count):
            if len(self.particles) >= self.MAX_PARTICLES:
                old = self.particles.pop(0)
                old.np.removeNode()
            np = self.root.attachNewNode(self._spark_geom)
            np.setPos(pos.x, pos.y, max(0.030, pos.z + 0.015))
            np.setLightOff(1)
            np.setShaderOff(1)
            np.setTransparency(TransparencyAttrib.MAlpha)

            ang = self._rng.uniform(0.0, 2.0 * math.pi)
            spd = self._rng.uniform(0.55, 1.55) * max(0.7, min(1.5, intensity))
            vz = self._rng.uniform(0.45, 1.35)
            vel = Vec3(math.cos(ang) * spd, math.sin(ang) * spd, vz)

            # High-contrast glowing fiery orange & gold sparks that pop clearly against the white board
            rgb = (1.0, 0.82, 0.12) if self._rng.random() < 0.45 else (1.0, 0.42, 0.02)
            scale = self._rng.uniform(0.75, 1.35)
            np.setScale(scale)
            np.setColor(rgb[0], rgb[1], rgb[2], 1.0)
            np.lookAt(pos + vel)
            self.particles.append(
                _Particle(
                    np=np,
                    vel=vel,
                    age=0.0,
                    lifetime=self._rng.uniform(0.18, 0.38),
                    kind="spark",
                    base_scale=scale,
                    base_rgb=rgb,
                )
            )

    def maybe_spawn_tire_dust(self, bot_idx: int, pos: Point3, bot_vel: Vec3, intensity: float) -> None:
        """Emit subtle translucent tire dust/smoke puffs when drifting or spinning wheels while pinned."""
        if intensity < 0.25 or self._dust_cd[bot_idx] > 0.0:
            return
        self._dust_cd[bot_idx] = 0.075 if intensity > 0.65 else 0.13
        if len(self.particles) >= self.MAX_PARTICLES:
            old = self.particles.pop(0)
            old.np.removeNode()

        np = self.root.attachNewNode(self._dust_geom)
        jitter_x = self._rng.uniform(-0.04, 0.04)
        jitter_y = self._rng.uniform(-0.05, 0.05)
        np.setPos(pos.x + jitter_x, pos.y + jitter_y, 0.016)
        np.setHpr(self._rng.uniform(0, 360), self._rng.uniform(-25, 25), self._rng.uniform(-25, 25))
        np.setLightOff(1)
        np.setShaderOff(1)
        np.setTransparency(TransparencyAttrib.MAlpha)

        vel = Vec3(
            -bot_vel.x * 0.22 + self._rng.uniform(-0.18, 0.18),
            -bot_vel.y * 0.22 + self._rng.uniform(-0.18, 0.18),
            self._rng.uniform(0.14, 0.34),
        )
        rgb = (0.58, 0.62, 0.68)
        scale = self._rng.uniform(0.75, 1.15) * (0.7 + 0.5 * intensity)
        np.setScale(scale)
        np.setColor(rgb[0], rgb[1], rgb[2], 0.48 * intensity)
        self.particles.append(
            _Particle(
                np=np,
                vel=vel,
                age=0.0,
                lifetime=self._rng.uniform(0.32, 0.52),
                kind="dust",
                base_scale=scale,
                base_rgb=rgb,
            )
        )

    def update(self, dt: float) -> None:
        self._dust_cd[0] = max(0.0, self._dust_cd[0] - dt)
        self._dust_cd[1] = max(0.0, self._dust_cd[1] - dt)

        alive: List[_Particle] = []
        for p in self.particles:
            p.age += dt
            if p.age >= p.lifetime:
                p.np.removeNode()
                continue
            frac = p.age / p.lifetime
            pos = p.np.getPos()

            if p.kind == "spark":
                p.vel.z -= 9.81 * dt
                nxt = pos + p.vel * dt
                if nxt.z < 0.005:
                    nxt.z = 0.005
                    p.vel.z = abs(p.vel.z) * 0.35
                    p.vel.x *= 0.72
                    p.vel.y *= 0.72
                p.np.setPos(nxt)
                if p.vel.lengthSquared() > 1e-4:
                    p.np.lookAt(nxt + p.vel)
                p.np.setScale(p.base_scale * (1.0 - 0.55 * frac))
                p.np.setColor(p.base_rgb[0], p.base_rgb[1] * (1.0 - 0.4 * frac), p.base_rgb[2] * (1.0 - 0.7 * frac), 1.0 - frac)
            else:
                # Expanding, fading tire dust puff
                p.vel *= max(0.0, 1.0 - 3.2 * dt)
                p.np.setPos(pos + p.vel * dt)
                p.np.setScale(p.base_scale * (1.0 + 1.45 * frac))
                p.np.setColor(p.base_rgb[0], p.base_rgb[1], p.base_rgb[2], 0.36 * (1.0 - frac))

            alive.append(p)
        self.particles = alive

    def cleanup(self) -> None:
        self.clear()
        self.root.removeNode()
