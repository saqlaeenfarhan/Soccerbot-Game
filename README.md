# Robo Soccer 3D Simulator

A 3D Python desktop simulator built with **Panda3D** and 3D rigid-body physics, modeling competitive 1v1 wireless RC Robo Soccer matches with authentic arena proportions, custom bot specs, and competition referee rules.

## Features

- **Exact Rulebook Arena & Ball:** 10 × 6 ft matte competition board, 5-inch bannered walls, two 18" × 6" recessed slot goals, and a 200 g / 7 cm round ball inside a university competition hall.
- **Interactive 3D Bot Garage & JSON Presets:** Choose from 4 archetypes (*NRC Blue Wedge*, *Green U-Cradle Striker*, *Titan Heavy Defender*, *Vortex V-Scoop*) or customize bracket shape (`U-Cradle`, `Low Wedge`, `V-Scoop`, `Heavy Bumper`), bracket length (≤ 20 cm), bracket angle ($\Theta \ge 90^\circ$), ground clearance, wedge height, ball-holding gap, inward ball pocket depth, chassis dimensions, wheel diameter, chassis material (`Steel`, `Aluminum`, `Acrylic`), total weight (≤ 3.0 kg), motor voltage (12–24 V), tire grip, paint color, and drive mode — all validated live against official competition limits and saveable to `presets/*.json`.
- **Competition Referee & Physics:**
  - Two **2.5-minute halves** (configurable `1 / 1.5 / 2.5 min` + optional Arcade Fouls `ON/OFF`) + optional **3-minute pre-match warm-up**
  - **+10 points** per goal, **-1 point** per foul (rear-ending opponent from behind or extra resets)
  - **7-second ball deadlock** & **tangled bot** automatic whistle resets
  - **1 free reset** per team per match
  - Live **LiPo battery drain / voltage sag** and **structural integrity damage**
  - **Interactive Halftime Maintenance** (free 100% repair, fresh battery, and mid-match re-tuning) and **Mid-Match Repair Timeout** (`-1 pt` per 10 simulated seconds, accelerated 10 s / 1.5 s real time, up to 3 min)
  - **Reckless Permanent-Damage Disqualification (DQ)**
- **Game Modes & AI:** Quick Match (`1P vs AI` or `Local 2P` on the same PC) + `Practice / Freeplay`. AI offers 3 tiers (`Rookie`, `Competitor`, `Champion`) × 3 playstyles (`U-Cradle Striker`, `Aggressive Rammer`, `Defensive Blocker`).
- **Cameras, Replays & Synthesized Audio:** Switchable **Sideline Broadcast**, **Goalpost Eye-Level**, and **Behind-Bot Chase** cameras, **0.38× slow-motion goal replays** (skippable with `Space` / `A` / `Cross`), 3D collision sparks & tire dust, and synthesized RPM/voltage motor whine, material impacts, wall scrape, whistles, and goal horn.

## Running the Simulator

### Windows (One-Click)
Double-click **`Play Robo Soccer.exe`** — on the first run it automatically creates `.venv`, installs `panda3d`, `numpy`, and `pillow` (requires Python 3.10–3.13), and launches the game.

### Manual Setup (Any OS)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

## Controls

| Action | Player 1 (Keyboard) | Player 2 (Local 2P Keyboard) | Xbox Controller | PlayStation Controller |
|---|---|---|---|---|
| **RC Drive (Default)** | `W` / `S`, `A` / `D` | `Up` / `Down`, `Left` / `Right` | **Dual-Stick RC:** Left Stick Y (throttle) + Right Stick X (steer)<br>**Right Stick Mode:** Right Stick (all movement) | **Dual-Stick RC:** Left Stick Y (throttle) + Right Stick X (steer)<br>**Right Stick Mode:** Right Stick (all movement) |
| **Tank-Drive (Toggle in Garage)** | `Q` / `A` left, `E` / `D` right | `U` / `J` left, `O` / `L` right | Left Stick Y (left) + Right Stick Y (right) | Left Stick Y (left) + Right Stick Y (right) |
| **Restart / Free Reset** | `R` | `Right Shift` / `Backspace` | `X` | `Square` |
| **Repair Timeout** | `T` | `P` | `Y` | `Triangle` |
| **Skip Replay / Warm-Up / Confirm** | `Space` | — | `A` | `Cross` |
| **Back / Close Overlay** | `Esc` | — | `B` | `Circle` |
| **Pause / Main Menu** | `Esc` | — | `Start` | `Options` |
| **Switch Camera / Garage Preview** | `C` | — | `RB` | `R1` |
| **Mute Audio** | `M` | — | `LB` | `L1` |
| **Menu & Slider Navigation** | Mouse | — | `D-Pad` / `Left Stick` | `D-Pad` / `Left Stick` |

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
