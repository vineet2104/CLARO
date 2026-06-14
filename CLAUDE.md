# CLAUDE.md — Detailed Setup & Technical Reference

This file contains detailed setup instructions, environment configuration, and technical notes for developers working on this codebase.

---

## Environment Setup

### Conda Environment

```bash
conda create -n agentic_mqa python=3.9
conda activate agentic_mqa

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install pybullet numpy opencv-python pillow
pip install ultralytics  # SAM3
pip install transformers accelerate bitsandbytes  # Molmo/RoboRefer
pip install google-genai  # Gemini API
pip install pyyaml
```

### Blender

Blender >= 4.4 is required for EEVEE rendering. Install headless:

```bash
# Download and extract
wget https://download.blender.org/release/Blender5.1/blender-5.1.0-linux-x64.tar.xz
tar -xf blender-5.1.0-linux-x64.tar.xz -C /opt/
ln -s /opt/blender-5.1.0-linux-x64/blender /opt/blender/blender
```

Requires a virtual display for headless operation:
```bash
Xvfb :100 -screen 0 1920x1080x24 &
export DISPLAY=:100
```

### Model Weights

| Model | Location | Source |
|-------|----------|--------|
| SAM3 | `third_party/sam3/sam3.pt` | Ultralytics |
| GraspGen | `checkpoints/graspgen/graspgen_robotiq_2f_140.yml` + weights | Custom |
| RoboRefer | Downloaded on first use | `Zhoues/RoboRefer-8B-SFT` |
| Molmo | Downloaded on first use | `allenai/Molmo-7B-D-0924` |
| VLPart (GraspMAS) | `graspmas/weights/swinbase_part_0a0000.pth` | Contact vineet |
| RAGT (GraspMAS) | `graspmas/weights/RAGT-3-3.pth` | Contact vineet |

### API Keys

Create `.env` in repo root (auto-loaded by `demo.py` at startup):
```
GOOGLE_API_KEY=...          # For Gemini direct (CLARO)
OPENAI_API_KEY=...          # For OpenAI GPT (OWG)
NV_API_KEY=...              # For NVIDIA API (Gemini via proxy)
XAI_API_KEY=...             # For xAI/Grok (optional)
OPENROUTER_API_KEY=...      # For OpenRouter (optional)
```

### Object Assets

Not tracked in git (too large). Required directories:
```
owg_robot/assets/unified_objects/   # ~25GB, main object set
owg_robot/assets/dtc_objects/       # ~8GB, DTC object set
owg_robot/assets/object_annotations_eval.json  # Object metadata (tracked)
```

---

## Architecture Details

### Process Flow

```
demo_parallel.py
  └── spawns N × demo.py workers (subprocess)
        └── demo.py loads config/benchmark.yaml (shared settings)
              └── sets up environment (RobotEnvUI)
                    └── dispatches by --method:
                          ├── claro: ClaroAgent.step() loop
                          │     ├── calls VLM (claro/models.py)
                          │     ├── dispatches perception (claro/perception.py)
                          │     └── dispatches actions (claro/actions.py)
                          ├── owg: RobotEnvUI.run_episode()
                          │     ├── SAM3 grounding + GR-ConvNet grasps
                          │     ├── VLM planning (pick/remove decisions)
                          │     └── grasp execution via env.put_grasps_in_tray()
                          ├── thinkgrasp: RobotEnvUI.run_episode()
                          │     ├── LangSAM grounding + GraspNet 6-DOF
                          │     └── VLM scene reasoning + targeted grasping
                          └── graspmas: run_graspmas_episode()
                                ├── VLPart detection + SAM segmentation
                                ├── Multi-agent VLM (observer/planner/coder)
                                └── RAGT grasp transformer for 6-DOF grasps
```

### Configuration

```
config/benchmark.yaml        ← SINGLE SOURCE OF TRUTH for fair comparison
                               Shared: max_actions, n_grasp_attempts, camera
                               claro: section (min_grasp_conf, n_6dof_attempts, ...)
                               owg: section (n_grasp_generation, policy_config, ...)
config/pyb/OWG.yaml          ← OWG VLM prompt templates and model names
config/pyb/env.yaml          ← Legacy env config (overridden by benchmark.yaml)
```

Both methods and `tools.py` read from `config/benchmark.yaml` at startup.
To change shared settings (budget, grasp retries, camera), edit only this file.

### Environment (owg_robot/)

- `env.py` — PyBullet world: gravity, table, robot, object spawning, physics
- `camera.py` — RGB-D capture, Blender rendering bridge, video recording
- `robot.py` — UR5 IK, joint control, gripper
- `ui.py` — `RobotEnvUI` wrapper combining env + camera + high-level API
- `objects.py` — Object loading from URDF

### Rendering Pipeline (robo_blender/)

Blender runs as a separate process connected via socket:
1. `server_launcher.py` starts Blender with `server/bridge_server.py`
2. `client/bridge_client.py` sends scene updates (object poses, textures)
3. Blender renders frames and returns images
4. After episode, `renderer.py` exports `.blend` with keyframed animation

### Perception Stack (tools.py)

1. **Scene graph** (`perceive_scene_v2`): VLM lists objects → structured YAML
2. **Grounding** (`perceive_find_object`): Pointing model → pixel coords → SAM3 → masks
3. **Object matching**: SAM mask ↔ PyBullet segmentation overlap → body ID

### Manipulation Stack (tools.py)

1. **Grasp** (`execute_grasp_and_remove`):
   - SAM mask → point cloud → GraspGen 6-DOF proposals → rank by angle
   - 3 attempts with SAM re-perception between retries
   - On success: lift → move to basket → release

2. **Push** (`execute_push`):
   - Find clear descent point via ray-trace over SAM occupancy mask
   - Close gripper → descend → sweep 3-20cm → lift
   - Push height: above object top to avoid collisions with neighbors

---

## Clutter Level Details

### Spawn Presets (`--clutter_level`)

| Level | Objects | Basket Scale | Two-Pass | Effect |
|-------|---------|--------------|----------|--------|
| `low` | 7-10 | 1.5× (larger) | No | Spread out, minimal occlusion |
| `medium` | 10-12 | 1.0× | No | Moderate pile, some occlusion |
| `high` (default) | 15 | 1.0× | Yes | Dense pile, heavy occlusion |

Two-pass spawn: First batch settles, then second batch dropped on top → deeper occlusion.

### Post-Hoc Clutter Categorization

The reported clutter category is determined by the **measured target occlusion** after
the scene settles, not by the spawn preset:

- `low`: target occlusion ≤ `--occlusion_threshold` (default 0.55)
- `high`: target occlusion > threshold

This means even with `--clutter_level high`, episodes where the target happens to
land on top (low occlusion) are categorized as `low`. The summary reports success
rate per category for a fair difficulty-aware analysis.

## Lighting Modes

| Mode | Implementation |
|------|---------------|
| `easy` | Blender matches PyBullet's default directional light — consistent, predictable |
| `hard` | Random indoor HDRI environment maps — variable shadows, reflections, color casts |

---

## Seed System

```
base_seed (--seed flag)
  └── episode_seed = base_seed + 1000 * episode_index
        ├── random.seed(episode_seed)  — object selection, spawn positions
        ├── np.random.seed(episode_seed) — physics noise
        └── spawn_seed = episode_seed + (attempt-1)*7  — retry variation
```

This ensures:
- Same seed → identical experiments across runs
- Each episode is independent (no cross-contamination)
- Spawn retries vary slightly while keeping the same objects

---

## Worker Recycling (Parallel Mode)

PyBullet leaks memory over many episodes. `--max_eps_per_subprocess` (default: 15) causes workers to exit cleanly after N episodes. The orchestrator detects this and relaunches them with the remaining episode list.

---

## Results Format

`results.jsonl` — one JSON object per line:
```json
{
  "episode": 0,
  "target_name": "ribbed candle",
  "target_occlusion": 0.0,
  "task_success": true,
  "status": "success",
  "total_vlm_steps": 4,
  "manipulation_actions": 1,
  "grasp_attempts": 1,
  "grasp_successes": 1,
  "push_attempts": 0,
  "push_successes": 0,
  "objects_removed": ["ribbed candle"],
  "model_name": "gcp/google/gemini-3.1-pro-preview",
  "method": "claro",
  "episode_seed": 7000000,
  "fail_reason": null
}
```

---

## Offline Rendering

Generate videos from `.blend` files saved during experiments:

```bash
# Single file
python scripts/render_blend_to_mp4.py path/to/scene.blend \
    --camera thirdperson --blender /opt/blender/blender

# All blends in a rollout directory
python scripts/render_blend_to_mp4.py rollouts/claro_20260531_*/

# Overwrite existing
python scripts/render_blend_to_mp4.py ... --overwrite

# Different camera
python scripts/render_blend_to_mp4.py ... --camera topdown
```

Camera presets: `thirdperson` (front-left, sees robot + objects + tray), `topdown` (perception camera), `side` (right side view).

Output: 720×720 H.264 MP4 at 10fps, EEVEE engine, ~14s per file.

---

## Common Issues

| Problem | Fix |
|---------|-----|
| `DISPLAY not set` | `export DISPLAY=:100` (needs Xvfb running) |
| Blender crashes on start | Check GPU drivers; use `--renderer pybullet` for debug |
| Target falls off table | Automatic retry (3 attempts with varied spawn seed) |
| VLM rate limit | Auto-retry with backoff; check `.env` keys |
| PyBullet memory leak | Use `demo_parallel.py` with `--max_eps_per_subprocess 15` |
| Objects interpenetrate | Increase settle time in `wait_until_all_still()` |
