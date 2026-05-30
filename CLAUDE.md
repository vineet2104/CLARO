# CLAUDE.md — Project Context for AI Assistants

> This file contains everything needed to understand, run, and debug the CLARO project.
> Read this fully before making any changes.

## What This Project Is

**CLARO** (VLM Agentic System for Open-Vocab Grasping) is an agentic robotic
grasping system. A VLM (Gemini 3.1 Pro) acts as a planner to grasp a specified
target object in an extremely cluttered tabletop scene. The target is typically
occluded, so the agent must strategically perceive the scene, identify
obstructors, clear them (push/grasp), and finally grasp the target into a basket.

**Success metric**: The target object's physical position (PyBullet) is inside
the basket/tray AABB. Checked after every manipulation step.

This is a research project — Vineet is benchmarking VLM planning for robotic
manipulation under heavy occlusion.

## Quick Reference

```
Project root:   /data/vineet/CLARO-Robot
Conda env:      agentic_mqa  (/home/vineet/.conda/envs/agentic_mqa, Python 3.9.18)
Blender:        $HOME/blender/blender (v5.1.0, compatible with v4.4+)
Entry point:    demo.py              (single-process agentic grasping)
Orchestrator:   demo_parallel.py     (multi-worker; spawns demo.py subprocesses)
Parent project: /data/vineet/Agentic_MQA (shared infrastructure via symlinks)
```

## How to Run Experiments

### Single-process (debugging / small runs)

```bash
conda activate agentic_mqa
cd /data/vineet/CLARO-Robot

# Single episode (fast iteration):
PYTHONDONTWRITEBYTECODE=1 BLENDER=$HOME/blender/blender DISPLAY=:100 \
CUDA_VISIBLE_DEVICES=0 python demo.py \
    --n_episodes 1 --only_ep 0 --vis 1 --verbose 1

# Full benchmark (50 episodes):
./run.sh

# Custom run:
PYTHONDONTWRITEBYTECODE=1 BLENDER=$HOME/blender/blender DISPLAY=:100 \
CUDA_VISIBLE_DEVICES=0 python demo.py \
    --model_name gcp/google/gemini-3.1-pro-preview \
    --pointing_model vlm \
    --pointing_vlm_model gcp/google/gemini-3.1-pro-preview \
    --n_episodes 20 \
    --n_objects 15 \
    --max_actions 10 \
    --seed 3000000
```

### Parallel (production runs)

```bash
./run_parallel.sh

# Or custom:
python demo_parallel.py \
    --n_workers 6 --n_gpus 1 \
    --n_episodes 50 --seed 3000000
```

### Key CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--n_episodes` | 50 | Number of grasping episodes |
| `--n_objects` | 15 | Objects per scene (clutter density) |
| `--max_actions` | 10 | Manipulation budget (grasp + push) |
| `--model_name` | `gcp/google/gemini-3.1-pro-preview` | Planner VLM |
| `--pointing_model` | `vlm` | Grounding backend: `vlm`, `roborefer`, `molmo` |
| `--pointing_vlm_model` | `gcp/google/gemini-3.1-pro-preview` | VLM for pointing |
| `--seed` | random | Master seed for reproducibility |
| `--renderer` | `blender` | `blender` (photorealistic) or `pybullet` (fast, ugly) |
| `--lighting_mode` | `easy` | `easy` (flat) or `hard` (HDRI + shadows) |
| `--only_ep N` | — | Run single episode index (debugging) |
| `--episodes` | — | Comma-separated episode list |
| `--vis 0\|1` | 1 | Blender scene sync (0 = headless, faster) |
| `--max_eps_per_subprocess` | 0 | Worker recycling (prevents PyBullet OOM) |

## Architecture

```
demo.py                    # Entry point: episode loop + agentic grasping
│                          #   run_grasping_loop() — conversational VLM loop
│                          #   check_target_in_basket() — PyBullet AABB success check
│
demo_parallel.py           # Multi-worker orchestrator
│                          #   Round-robin episode assignment, worker recycling,
│                          #   result merging
│
prompts/system_prompt.txt  # System prompt: 4 tools, strategy, JSON output format
│
models.py                  # VLM API routing (NVIDIA/Gemini/OpenAI), JSON parsing
tools.py                   # perceive_scene_v2, perceive_find_object,
│                          #   execute_grasp_and_remove, execute_push,
│                          #   SAM3/RoboRefer/Molmo loading
│
# ── Symlinked from /data/vineet/Agentic_MQA ──
owg_robot/                 # PyBullet env, UR5 robot, camera, object spawning
robo_blender/              # Blender EEVEE rendering backend
third_party/               # SAM3, GraspGen, RoboRefer model code
config/                    # PyBullet env config (env.yaml)
checkpoints/               # Model weights (GraspGen)
owg/                       # Utility library (config loading, GPT utils)
grasp_gen/                 # GraspGen inference server
```

## Data Flow — One Episode

```
1. Load object_annotations_eval.json
   → 82 targets (role='target') + 313 distractors (role='distractor')

2. Pick 1 target + 14 distractors (seeded RNG)
   → Target spawned FIRST → settles at bottom → gets occluded

3. PyBullet scene: spawn objects → containment walls → settle →
   remove walls → settle again → Blender enabled

4. Find target_obj_id in env.obj_ids by name match
   Compute occlusion stats (target typically 40-90% occluded)

5. Agentic loop (run_grasping_loop):
   ┌─────────────────────────────────────────────────────────────┐
   │ For each step:                                              │
   │  1. Check success (target in basket?) → break if yes       │
   │  2. Capture Blender RGB                                     │
   │  3. Build user prompt (task + tool result + budget info)    │
   │  4. Call VLM with full conversation history                 │
   │  5. Parse JSON → execute tool                              │
   │  6. If manipulation → invalidate grounding, update scene   │
   │  7. Loop until success / budget exhausted / max steps      │
   └─────────────────────────────────────────────────────────────┘

6. Record result to results.jsonl + summary.json
```

## Tools (4 available to the agent)

| Tool | What it does | Budget |
|------|-------------|--------|
| `perceive_scene` | Main VLM generates YAML scene graph (objects, relations, positions) | Free |
| `perceive_find_object(name)` | Grounding model locates object → SAM3 mask → marker IDs | Free |
| `grasp_and_remove(id)` | GraspGen 6-DOF grasp (3 retries) → place in basket | 1 action |
| `push(id, dir, dist)` | Closed-gripper sweep (left/right/up/down, 3-20cm) | 1 action |

**Key constraint**: `grasp_and_remove` and `push` require valid marker IDs from
a preceding `perceive_find_object` call. Marker IDs become stale after any
manipulation — agent must re-perceive before the next action.

## Object System

**Annotations file**: `owg_robot/assets/object_annotations_eval.json` (395 entries)
- 82 with `role='target'` — these are the grasping targets
- 313 with `role='distractor'` — scene fillers

Each entry has: `obj_name`, `source` (unified/dtc), `name` (display name),
`color`, `size_cm`, `role`, `graspable`.

**Asset directories** (symlinked):
- `owg_robot/assets/unified_objects/` (1020 dirs, ~12 GB)
- `owg_robot/assets/dtc_objects/` (776 dirs, ~22 GB)

Assets are NOT in git — downloaded via `python scripts/download_assets.py` in the
parent Agentic_MQA project.

## Output Structure

```
rollouts/claro_YYYYMMDD_HHMMSS/
├── run_config.json              # CLI args + seed
├── results.jsonl                # One JSON line per episode (crash-safe)
├── summary.json                 # Aggregate: success_rate, grasp/push stats
└── ep_000_grasp_baby_spoon/
    ├── selected_objects.json    # Target + distractors chosen
    ├── ep_000_..._task.json     # Task, target_obj_id, occlusion %
    ├── ep_000_..._log.log       # Full episode log (stdout + detailed prompts)
    ├── ep_000_..._video.mp4     # PyBullet video recording
    └── vlm_steps/
        ├── system_prompt.txt
        ├── step_1_img1.png      # Clean RGB sent to VLM
        ├── step_1_prompt.txt    # Full user prompt text
        ├── step_1_response.json # VLM's JSON response
        ├── step_1_scene_graph.yaml  # (perceive_scene only)
        ├── step_1_img2.png      # Scene graph overlay (debug, NOT sent to VLM)
        ├── step_2_point.png     # Pointing model output (perceive_find_object)
        ├── step_2_seg.png       # SAM3 segmentation mask
        └── ...
```

## How to Debug

### Episode failed — where to look

1. **Log file**: `ep_NNN_grasp_xxx/ep_NNN_..._log.log`
   - Contains full prompts sent to VLM (in `[LOG]` sections)
   - Contains full VLM JSON responses
   - Shows tool execution results

2. **VLM steps directory**: `vlm_steps/`
   - `step_N_prompt.txt` — exact text the VLM received
   - `step_N_response.json` — what it responded
   - `step_N_img1.png` — what image it saw
   - `step_N_scene_graph.yaml` — scene graph it produced (if perceive_scene)
   - `step_N_point.png` / `step_N_seg.png` — grounding/segmentation debug

3. **Task file**: `ep_NNN_..._task.json`
   - Target name, target_obj_id, occlusion percentage
   - If target_occlusion is very high (>90%), expect multiple manipulations needed

4. **results.jsonl** — check `fail_reason` field:
   - `"Manipulation budget exhausted"` — agent used 10 actions without reaching target
   - `"Perception loop"` — agent kept calling perceive_scene/find_object without acting
   - `"Maximum steps exceeded"` — hit the hard step limit
   - `"uncaught: ..."` — code crash

### Common failure patterns

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| `ModuleNotFoundError: pybullet` | Wrong Python env | `conda activate agentic_mqa` |
| `cannot connect to X server` | No display | `export DISPLAY=:100` (or start Xvfb) |
| Blender timeout / crash | Blender binary missing | `export BLENDER=$HOME/blender/blender` |
| `RateLimitError` | API rate limit | Reduce `--n_workers` or wait |
| Target not found in scene | Fell off table during spawn | Automatic skip + next ep |
| "No grounding" error | VLM called grasp without perceive_find_object first | VLM prompt issue |
| PyBullet OOM after many eps | Mesh memory leak | Use `--max_eps_per_subprocess 15` |
| All grasps failing | Object too large/small for gripper | Check `graspable` field |

### Quick diagnostic commands

```bash
# Check if a rollout succeeded:
cat rollouts/claro_*/summary.json | python -m json.tool

# Count successes/failures:
cat rollouts/claro_*/results.jsonl | python -c "
import json, sys
lines = [json.loads(l) for l in sys.stdin if l.strip()]
s = sum(1 for r in lines if r.get('task_success'))
print(f'{s}/{len(lines)} succeeded ({s/len(lines)*100:.1f}%)')
"

# Check a specific episode's VLM conversation:
cat rollouts/claro_*/ep_005_*/vlm_steps/step_*_response.json | python -m json.tool

# Find episodes that crashed:
grep '"status": "error"' rollouts/claro_*/results.jsonl

# Check worker logs in parallel runs:
tail -20 rollouts/claro_*/worker_0/worker.log
```

### Running with PyBullet-only renderer (faster, no Blender needed)

```bash
python demo.py --renderer pybullet --vis 0 --n_episodes 5
```
This skips Blender entirely — useful for testing logic without photo-realistic images.
Note: VLM performance will be worse since PyBullet renders are lower quality.

## API Keys & Model Routing

Keys loaded from `.env` (symlinked to Agentic_MQA's `.env`):
- `NVIDIA_API_KEY` / `NV_API_KEY` — for `gcp/*`, `azure/*`, `aws/*`, `nvidia/*` prefixed models
- `GOOGLE_API_KEY` — for direct Gemini API (`gemini-*` without prefix)
- `OPENAI_API_KEY` — for OpenAI direct

Routing (in `models.py`): prefix-based dispatch in `call_model()`.

**Default model**: `gcp/google/gemini-3.1-pro-preview` (routed via NVIDIA API).

## Reproducibility

- `--seed` sets `base_seed` (random if omitted), saved in `run_config.json`
- `episode_seed = base_seed + 1000 * ep`
- Same seed + same annotations → identical scenes/targets across runs
- Table textures deterministic per episode seed

**Frozen seed for experiments**: `3000000` (used in `run.sh` / `run_parallel.sh`).

## Success Check Implementation

```python
def check_target_in_basket(env, target_obj_id):
    """PyBullet AABB check — is target (x,y) inside the tray?"""
    pos, _ = p.getBasePositionAndOrientation(target_obj_id)
    aabb = p.getAABB(env.target_id, -1)  # tray body
    x, y = pos[0], pos[1]
    return (aabb[0][0] < x < aabb[1][0] and aabb[0][1] < y < aabb[1][1])
```

Called after every `grasp_and_remove` or `push` action. The tray is at
`[0.7, 0.0, 0.785]` — the `execute_grasp_and_remove` function in `tools.py`
moves the grasped object to this location.

## Relationship to Agentic_MQA

CLARO is a **fork/port** of Agentic_MQA's agentic pipeline, stripped down to
grasping only. Shared infrastructure is symlinked (not copied) to avoid duplication.

**What's shared** (symlinks to `/data/vineet/Agentic_MQA/`):
- `owg_robot/` — robot env, physics, camera, object loading
- `robo_blender/` — Blender rendering
- `third_party/` — SAM3, GraspGen, RoboRefer
- `config/` — PyBullet env config
- `checkpoints/` — model weights
- `owg/`, `grasp_gen/` — utility libraries
- `.env` — API keys

**What's different in CLARO**:
- `demo.py` — new conversational grasping loop (no questions, no answer_question)
- `demo_parallel.py` — simplified orchestrator (no question-type scheduling)
- `prompts/system_prompt.txt` — grasping-focused (4 tools, no answer tool)
- No `questions.py`, no prompt variants, no A/B markers, no answer evaluation
- Success = physical basket check (not letter comparison)

## Gotchas and Pitfalls

- **`marker_map` keys**: Integer in memory, string after JSON roundtrip.
- **Non-contiguous array crash**: Always `np.ascontiguousarray()` before `cv2.putText`.
- **PyBullet object IDs start at 6** (0-5: plane, table, tray, robot, gripper parts).
- **Target spawned first** means `env.obj_ids[0]` is likely the target, but always verify by name match (objects can shift during spawn).
- **PyBullet always headless** (`p.DIRECT`) — `--vis` only controls Blender.
- **`execute_grasp_and_remove` has 3 internal retries** — a single call may attempt up to 3 grasps with different angles.
- **After grasp/push, ALL marker IDs become stale** — agent must call `perceive_find_object` again.
- **Worker recycling** (`--max_eps_per_subprocess 15`) — PyBullet leaks ~700 MB/episode in mesh memory. Without recycling, workers OOM after ~40 episodes.
- **Blender port conflicts** — each parallel worker needs a unique port (handled by `9876 + worker_id`).
- **Object may fall off table** during spawn/settle — `demo.py` detects this and skips the episode with `skip_reason='target_not_in_scene'`.

## Conventions

- **No commits until user (Vineet) approves.**
- **Episode directories** named `ep_NNN_grasp_<target_name>`.
- **`results.jsonl`** appended after each episode (crash-safe).
- **Tee logging**: stdout+stderr → terminal + log file.
- **All VLM-facing images are clean RGB** — no overlays, no annotations. Debug overlays saved separately as `img2.png`.
