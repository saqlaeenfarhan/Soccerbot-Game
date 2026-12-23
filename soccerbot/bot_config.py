"""SoccerBot configuration, competition rulebook validator, presets, and JSON persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from .constants import (
    BOT_MAX_HEIGHT,
    BOT_MAX_LENGTH,
    BOT_MAX_WEIGHT,
    BOT_MAX_WIDTH,
    BOT_MIN_WEIGHT,
    BRACKET_MAX_ANGLE_DEG,
    BRACKET_MAX_LENGTH_CM,
    BRACKET_MIN_ANGLE_DEG,
    BRACKET_MIN_LENGTH_CM,
    MOTOR_MAX_VOLTAGE,
    MOTOR_MIN_VOLTAGE,
)

BRACKET_SHAPES = ("u_cradle", "wedge", "v_scoop", "bumper")
BRACKET_LABELS = {
    "u_cradle": "U-Cradle Fork",
    "wedge": "Low Flat Wedge",
    "v_scoop": "Flared V-Scoop",
    "bumper": "Heavy Flat Bumper",
}

GAMEPAD_MODES = ("dual_rc", "right_stick", "tank")
GAMEPAD_MODE_LABELS = {
    "dual_rc": "Dual-Stick RC (L-Throt + R-Steer)",
    "right_stick": "Single Right Stick (All Movement)",
    "tank": "Tank-Drive (L+R Tracks)",
}

CHASSIS_MATERIALS = ("steel", "aluminum", "acrylic")
MATERIAL_LABELS = {
    "steel": "Steel (Heavy Armor)",
    "aluminum": "Aluminum (Slick Glide)",
    "acrylic": "Acrylic / PVC (Light)",
}
MATERIAL_PROPS: Dict[str, Dict[str, float]] = {
    "steel": {
        "armor_mult": 1.22,
        "restitution": 0.28,
        "wall_friction": 0.085,
        "bot_friction": 0.14,
        "is_metal": 1.0,
    },
    "aluminum": {
        "armor_mult": 1.06,
        "restitution": 0.34,
        "wall_friction": 0.055,
        "bot_friction": 0.11,
        "is_metal": 1.0,
    },
    "acrylic": {
        "armor_mult": 0.86,
        "restitution": 0.40,
        "wall_friction": 0.145,
        "bot_friction": 0.20,
        "is_metal": 0.0,
    },
}

COLOR_PALETTE: Dict[str, Tuple[float, float, float]] = {
    "Cobalt Blue": (0.14, 0.42, 0.88),
    "Forest Green": (0.11, 0.50, 0.24),
    "Crimson Red": (0.82, 0.16, 0.18),
    "Amber Gold": (0.90, 0.65, 0.10),
    "Stealth Carbon": (0.16, 0.18, 0.22),
    "Electric Cyan": (0.08, 0.72, 0.82),
    "Royal Purple": (0.50, 0.22, 0.78),
    "Blaze Orange": (0.92, 0.38, 0.08),
}


@dataclass
class BotConfig:
    """Physical, geometric, and electrical build specification for one SoccerBot."""

    name: str = "NRC Blue Wedge"
    bracket_shape: str = "wedge"          # u_cradle | wedge | v_scoop | bumper
    bracket_length_cm: float = 18.0       # Width/span of bracket <= 20.0 cm
    bracket_depth_cm: float = 5.5         # Forward protrusion depth (cm); chassis_length + depth <= 25 cm
    bracket_height_cm: float = 4.6        # Adjustable height of wedge / bracket (2.5 .. 14.0 cm)
    bracket_clearance_cm: float = 0.8     # Adjustable ground clearance under bracket (0.3 .. 4.0 cm)
    bracket_gap_cm: float = 9.6           # Adjustable ball-holding gap width (7.2 .. 16.0 cm)
    pocket_depth_cm: float = 3.8          # Inward recessed ball-hold pocket depth inside wedge/bumper (0 .. 6.0 cm)
    bracket_angle_deg: float = 95.0       # >= 90.0 deg (angle between bracket and bot)
    weight_kg: float = 2.5                # 1.2 .. 3.0 kg
    voltage_v: float = 20.0               # 12.0 .. 24.0 V
    tire_grip: float = 0.82               # 0.50 .. 1.00 (rubber compound)
    chassis_length_cm: float = 18.5       # Base body length (chassis + bracket_depth <= 25 cm)
    chassis_width_cm: float = 20.0        # Overall bot width <= 25 cm
    chassis_height_cm: float = 11.0       # Overall bot height <= 20 cm
    wheel_diameter_cm: float = 6.6        # Wheel outer diameter (4.5 .. 8.5 cm)
    color_name: str = "Cobalt Blue"
    material: str = "aluminum"            # "steel" | "aluminum" | "acrylic"
    control_mode: str = "rc"              # Keyboard: "rc" (Throttle+Steer) or "tank"
    gamepad_mode: str = "dual_rc"         # Gamepad: "dual_rc" | "right_stick" | "tank"

    def material_props(self) -> Dict[str, float]:
        return MATERIAL_PROPS.get(self.material, MATERIAL_PROPS["aluminum"])

    def rgb(self) -> Tuple[float, float, float]:
        return COLOR_PALETTE.get(self.color_name, (0.14, 0.42, 0.88))

    def bracket_protrusion_cm(self) -> float:
        """Forward protrusion of the chosen bracket in cm."""
        return self.bracket_depth_cm

    def total_length_cm(self) -> float:
        return self.chassis_length_cm + self.bracket_depth_cm

    def effective_height_cm(self) -> float:
        return max(
            self.chassis_height_cm,
            self.bracket_clearance_cm + self.bracket_height_cm,
            self.wheel_diameter_cm + 0.5,
        )

    def validate(self) -> Tuple[bool, List[str]]:
        """Validate against official Robo Soccer competition limits."""
        errors: List[str] = []
        if self.bracket_shape not in BRACKET_SHAPES:
            errors.append(f"Invalid bracket shape: {self.bracket_shape}")
        if not (BOT_MIN_WEIGHT <= self.weight_kg <= BOT_MAX_WEIGHT):
            errors.append(
                f"Weight {self.weight_kg:.2f} kg outside allowed {BOT_MIN_WEIGHT:.1f}-{BOT_MAX_WEIGHT:.1f} kg."
            )
        if not (MOTOR_MIN_VOLTAGE <= self.voltage_v <= MOTOR_MAX_VOLTAGE):
            errors.append(
                f"Motor voltage {self.voltage_v:.1f}V outside allowed {MOTOR_MIN_VOLTAGE:.0f}-{MOTOR_MAX_VOLTAGE:.0f}V."
            )
        if not (BRACKET_MIN_LENGTH_CM <= self.bracket_length_cm <= BRACKET_MAX_LENGTH_CM):
            errors.append(
                f"Bracket length {self.bracket_length_cm:.1f} cm exceeds max {BRACKET_MAX_LENGTH_CM:.0f} cm."
            )
        if self.bracket_angle_deg < BRACKET_MIN_ANGLE_DEG:
            errors.append(
                f"Bracket angle {self.bracket_angle_deg:.0f} deg violates Theta >= 90 deg (no grabbing)."
            )
        if self.bracket_angle_deg > BRACKET_MAX_ANGLE_DEG:
            errors.append(
                f"Bracket angle {self.bracket_angle_deg:.0f} deg exceeds {BRACKET_MAX_ANGLE_DEG:.0f} deg."
            )
        if not (2.5 <= self.bracket_height_cm <= 14.0):
            errors.append(f"Bracket/wedge height {self.bracket_height_cm:.1f} cm outside 2.5-14.0 cm.")
        if not (0.3 <= self.bracket_clearance_cm <= 4.0):
            errors.append(f"Bracket ground clearance {self.bracket_clearance_cm:.1f} cm outside 0.3-4.0 cm.")
        if not (7.2 <= self.bracket_gap_cm <= 16.0):
            errors.append(f"Bracket ball gap {self.bracket_gap_cm:.1f} cm outside 7.2-16.0 cm.")
        if not (0.0 <= self.pocket_depth_cm <= 6.0):
            errors.append(f"Inward ball pocket depth {self.pocket_depth_cm:.1f} cm outside 0.0-6.0 cm.")
        if not (4.5 <= self.wheel_diameter_cm <= 8.5):
            errors.append(f"Wheel diameter {self.wheel_diameter_cm:.1f} cm outside 4.5-8.5 cm.")

        # Overall bounding box check: 25 x 25 x 20 cm
        total_len_cm = self.total_length_cm()
        if total_len_cm > BOT_MAX_LENGTH * 100.0 + 0.05:
            errors.append(
                f"Total length {total_len_cm:.1f} cm exceeds 25 cm limit."
            )
        if self.chassis_width_cm > BOT_MAX_WIDTH * 100.0 + 0.05:
            errors.append(
                f"Width {self.chassis_width_cm:.1f} cm exceeds 25 cm limit."
            )
        if self.effective_height_cm() > BOT_MAX_HEIGHT * 100.0 + 0.05:
            errors.append(
                f"Height {self.effective_height_cm():.1f} cm exceeds 20 cm limit."
            )
        return (len(errors) == 0, errors)

    def derived_performance(self) -> Dict[str, float]:
        """Compute physical performance parameters from hardware configuration."""
        v_norm = (self.voltage_v - MOTOR_MIN_VOLTAGE) / (MOTOR_MAX_VOLTAGE - MOTOR_MIN_VOLTAGE)
        w_norm = (self.weight_kg - BOT_MIN_WEIGHT) / (BOT_MAX_WEIGHT - BOT_MIN_WEIGHT)
        wd_norm = (self.wheel_diameter_cm - 4.5) / (8.5 - 4.5)  # Larger wheels = slightly higher top speed, less torque

        max_speed = 1.60 + 1.12 * v_norm - 0.26 * w_norm + 0.16 * (wd_norm - 0.5)
        drive_force = (14.8 + 9.2 * v_norm) * (0.78 + 0.32 * self.tire_grip) * (1.08 - 0.16 * wd_norm)
        turn_torque = (2.6 + 1.6 * v_norm) * (0.85 + 0.25 * self.tire_grip)
        battery_drain_rate = 0.0022 + 0.0038 * (v_norm ** 1.45)
        armor_bonus = {"bumper": 1.25, "wedge": 1.12, "u_cradle": 0.95, "v_scoop": 1.00}.get(
            self.bracket_shape, 1.0
        )
        mat_p = self.material_props()
        max_integrity = (80.0 + 40.0 * w_norm) * armor_bonus * mat_p["armor_mult"]

        return {
            "max_speed": max_speed,
            "drive_force": drive_force,
            "turn_torque": turn_torque,
            "battery_drain_rate": battery_drain_rate,
            "max_integrity": max_integrity,
            "lateral_grip": 5.5 + 8.5 * self.tire_grip,
            "restitution": mat_p["restitution"],
            "wall_friction": mat_p["wall_friction"],
            "bot_friction": mat_p["bot_friction"],
            "is_metal": mat_p["is_metal"],
        }

    def clamped(self) -> "BotConfig":
        """Return a copy clamped strictly inside legal competition bounds."""
        cfg = BotConfig(**asdict(self))
        if cfg.bracket_shape not in BRACKET_SHAPES:
            cfg.bracket_shape = "u_cradle"
        if cfg.material not in CHASSIS_MATERIALS:
            cfg.material = "aluminum"
        if cfg.control_mode not in ("rc", "tank"):
            cfg.control_mode = "rc"
        if cfg.gamepad_mode not in GAMEPAD_MODES:
            cfg.gamepad_mode = "dual_rc"
        cfg.weight_kg = max(BOT_MIN_WEIGHT, min(BOT_MAX_WEIGHT, round(cfg.weight_kg, 2)))
        cfg.voltage_v = max(MOTOR_MIN_VOLTAGE, min(MOTOR_MAX_VOLTAGE, round(cfg.voltage_v, 1)))
        cfg.bracket_length_cm = max(
            BRACKET_MIN_LENGTH_CM, min(BRACKET_MAX_LENGTH_CM, round(cfg.bracket_length_cm, 1))
        )
        cfg.bracket_depth_cm = max(2.0, min(9.5, round(cfg.bracket_depth_cm, 1)))
        cfg.bracket_height_cm = max(2.5, min(14.0, round(cfg.bracket_height_cm, 1)))
        cfg.bracket_clearance_cm = max(0.3, min(4.0, round(cfg.bracket_clearance_cm, 1)))
        cfg.pocket_depth_cm = max(0.0, min(min(6.0, cfg.bracket_depth_cm + 2.5), round(cfg.pocket_depth_cm, 1)))
        cfg.bracket_angle_deg = max(
            BRACKET_MIN_ANGLE_DEG, min(BRACKET_MAX_ANGLE_DEG, round(cfg.bracket_angle_deg, 1))
        )
        cfg.tire_grip = max(0.50, min(1.00, round(cfg.tire_grip, 2)))
        cfg.wheel_diameter_cm = max(4.5, min(8.5, round(cfg.wheel_diameter_cm, 1)))

        max_body_len = max(12.0, 25.0 - cfg.bracket_depth_cm)
        cfg.chassis_length_cm = max(12.0, min(max_body_len, round(cfg.chassis_length_cm, 1)))
        cfg.chassis_width_cm = max(14.0, min(24.5, round(cfg.chassis_width_cm, 1)))
        cfg.chassis_height_cm = max(6.5, min(19.5, round(cfg.chassis_height_cm, 1)))
        # Clamp bracket_gap_cm AFTER chassis_width_cm is clamped!
        max_gap = max(7.2, min(16.0, cfg.chassis_width_cm - 3.6))
        cfg.bracket_gap_cm = max(7.2, min(max_gap, round(cfg.bracket_gap_cm, 1)))
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BotConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered).clamped()


DEFAULT_PRESETS: List[BotConfig] = [
    BotConfig(
        name="NRC Blue Wedge",
        bracket_shape="wedge",
        bracket_length_cm=18.5,
        bracket_depth_cm=5.5,
        bracket_height_cm=4.6,
        pocket_depth_cm=3.8,
        bracket_angle_deg=95.0,
        weight_kg=2.5,
        voltage_v=20.0,
        tire_grip=0.82,
        chassis_length_cm=18.5,
        chassis_width_cm=20.0,
        chassis_height_cm=11.0,
        wheel_diameter_cm=6.6,
        color_name="Cobalt Blue",
        material="steel",
    ),
    BotConfig(
        name="Green U-Cradle Striker",
        bracket_shape="u_cradle",
        bracket_length_cm=18.0,
        bracket_depth_cm=5.8,
        bracket_height_cm=4.4,
        pocket_depth_cm=0.0,
        bracket_angle_deg=96.0,
        weight_kg=2.2,
        voltage_v=22.0,
        tire_grip=0.88,
        chassis_length_cm=18.5,
        chassis_width_cm=21.0,
        chassis_height_cm=10.5,
        wheel_diameter_cm=6.6,
        color_name="Forest Green",
        material="aluminum",
    ),
    BotConfig(
        name="Titan Heavy Defender",
        bracket_shape="bumper",
        bracket_length_cm=20.0,
        bracket_depth_cm=3.0,
        bracket_height_cm=5.2,
        pocket_depth_cm=2.2,
        bracket_angle_deg=120.0,
        weight_kg=3.0,
        voltage_v=15.0,
        tire_grip=0.95,
        chassis_length_cm=21.0,
        chassis_width_cm=23.0,
        chassis_height_cm=13.0,
        wheel_diameter_cm=7.0,
        color_name="Crimson Red",
        material="steel",
    ),
    BotConfig(
        name="Vortex V-Scoop",
        bracket_shape="v_scoop",
        bracket_length_cm=19.0,
        bracket_depth_cm=5.5,
        bracket_height_cm=4.4,
        pocket_depth_cm=0.0,
        bracket_angle_deg=118.0,
        weight_kg=1.8,
        voltage_v=24.0,
        tire_grip=0.76,
        chassis_length_cm=18.5,
        chassis_width_cm=20.0,
        chassis_height_cm=10.0,
        wheel_diameter_cm=6.4,
        color_name="Amber Gold",
        material="acrylic",
    ),
]


def presets_dir() -> Path:
    root = Path(__file__).resolve().parent.parent / "presets"
    root.mkdir(parents=True, exist_ok=True)
    return root


def ensure_default_presets() -> None:
    """Write built-in presets to presets/ if they don't exist yet."""
    pdir = presets_dir()
    for cfg in DEFAULT_PRESETS:
        slug = _slugify(cfg.name)
        fp = pdir / f"{slug}.json"
        if not fp.exists():
            save_bot_preset(cfg, fp)


def _slugify(name: str) -> str:
    clean = "".join(c.lower() if c.isalnum() else "_" for c in name.strip())
    while "__" in clean:
        clean = clean.replace("__", "_")
    return clean.strip("_") or "custom_bot"


def save_bot_preset(cfg: BotConfig, filepath: Path | None = None) -> Path:
    pdir = presets_dir()
    target = filepath or (pdir / f"{_slugify(cfg.name)}.json")
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(cfg.clamped().to_dict(), fh, indent=2)
    return target


def load_all_presets() -> List[BotConfig]:
    ensure_default_presets()
    pdir = presets_dir()
    results: List[BotConfig] = []
    for fp in sorted(pdir.glob("*.json")):
        try:
            with open(fp, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            results.append(BotConfig.from_dict(data))
        except Exception:
            continue
    if not results:
        return [BotConfig(**asdict(p)) for p in DEFAULT_PRESETS]
    return results
