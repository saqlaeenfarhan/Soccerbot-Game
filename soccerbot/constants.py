"""Exact physical and match-rule constants for competitive 1v1 Robo Soccer.

All spatial dimensions are in SI meters (1 scene unit = 1 meter), Z-up.
Arena X-axis runs along the 10 ft length (Team A defends -X, attacks +X; Team B defends +X, attacks -X).
Arena Y-axis runs along the 6 ft width.
"""

FT_TO_M = 0.3048
IN_TO_M = 0.0254
CM_TO_M = 0.01

# ---------------------------------------------------------------------------
# Arena Specification (Rulebook Page 6)
# ---------------------------------------------------------------------------
ARENA_LENGTH = 10.0 * FT_TO_M          # 3.048 m (X-axis)
ARENA_WIDTH = 6.0 * FT_TO_M            # 1.8288 m (Y-axis)
ARENA_HALF_L = ARENA_LENGTH * 0.5      # 1.524 m
ARENA_HALF_W = ARENA_WIDTH * 0.5       # 0.9144 m
WALL_HEIGHT = 5.0 * IN_TO_M            # 0.127 m (5 inches)
WALL_THICKNESS = 0.14                  # Solid thick colliders to prevent tunneling

GOAL_WIDTH = 18.0 * IN_TO_M            # 0.4572 m (18 inches)
GOAL_HALF_W = GOAL_WIDTH * 0.5         # 0.2286 m
GOAL_HEIGHT = 6.0 * IN_TO_M            # 0.1524 m (6 inches)
GOAL_DEPTH = 0.28                      # Recessed dark goal box depth behind end wall

CENTER_CIRCLE_RADIUS = 0.28            # ~28 cm center kickoff circle
CREASE_RADIUS = 0.38                   # Goal crease D-arc radius
START_OFFSET_X = 0.92                  # Bot starting marks on each half (+/- 0.92 m)

# ---------------------------------------------------------------------------
# Ball Specification (Rulebook Page 6)
# ---------------------------------------------------------------------------
BALL_DIAMETER = 7.0 * CM_TO_M          # 0.070 m (max 7 cm)
BALL_RADIUS = BALL_DIAMETER * 0.5      # 0.035 m
BALL_MASS = 0.200                      # 200 g

# ---------------------------------------------------------------------------
# Bot Physical Limits (Rulebook Pages 4–5)
# ---------------------------------------------------------------------------
BOT_MAX_LENGTH = 25.0 * CM_TO_M        # 0.25 m
BOT_MAX_WIDTH = 25.0 * CM_TO_M         # 0.25 m
BOT_MAX_HEIGHT = 20.0 * CM_TO_M        # 0.20 m
BOT_MAX_WEIGHT = 3.0                   # 3.0 kg
BOT_MIN_WEIGHT = 1.2                   # Realistic min build weight (kg)

MOTOR_MIN_VOLTAGE = 12.0               # 12 V
MOTOR_MAX_VOLTAGE = 24.0               # 24 V

BRACKET_MAX_LENGTH_CM = 20.0           # 20 cm max bracket length
BRACKET_MIN_LENGTH_CM = 6.0            # Practical min length
BRACKET_MIN_ANGLE_DEG = 90.0           # Angle between bracket and bot Theta >= 90 deg
BRACKET_MAX_ANGLE_DEG = 150.0          # Upper bound for flared wings

# ---------------------------------------------------------------------------
# Match Timing, Scoring & Referee Rules (Rulebook Pages 7–10)
# ---------------------------------------------------------------------------
WARMUP_DURATION_SEC = 180.0            # 3 minutes pre-match setup & testing
HALF_DURATION_SEC = 150.0              # 2.5 minutes per half
HALFTIME_DURATION_SEC = 60.0           # 1 minute maintenance break (skippable)
MAX_REPAIR_TIMEOUT_SEC = 180.0         # Max 3 minutes simulated repair timeout
REPAIR_PENALTY_INTERVAL_SEC = 10.0     # -1 point per 10 simulated seconds
REPAIR_SIM_SPEED_MULT = 10.0 / 1.5     # 10 simulated seconds per 1.5 real seconds

POINTS_PER_GOAL = 10                   # +10 points per goal
POINTS_PER_FOUL = -1                   # -1 point per foul
DEADLOCK_LIMIT_SEC = 7.0               # 7-second simultaneous ball fight -> reset
TANGLE_LIMIT_SEC = 3.5                 # Tangled / pinned immobility threshold -> reset
FREE_RESETS_PER_TEAM = 1               # 1 free reset per team per match

# Physics / Rear-hit foul thresholds
REAR_FOUL_MIN_IMPACT_SPEED = 0.85      # m/s relative closing speed to count as rear hit
REAR_FOUL_COOLDOWN_SEC = 1.6           # Prevent double-counting one collision
RECKLESS_DQ_IMPACT_SPEED = 2.65        # Severe reckless rear ram speed threshold

# Physics simulation step
PHYSICS_FIXED_DT = 1.0 / 240.0
PHYSICS_MAX_SUBSTEPS = 12

# Team identifiers
TEAM_A = 0  # Blue / Left side (-X)
TEAM_B = 1  # Green/Red / Right side (+X)
