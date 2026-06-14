# CLARO: VLM-Driven Agentic Grasping in Clutter

A benchmarking framework for evaluating VLM-driven robotic grasping methods in cluttered tabletop scenes. The system provides a configurable simulation environment with varying clutter densities and lighting conditions, and a modular interface for plugging in different grasping methods.

## How to Use OWG

All arguments remain the same as the default usage. To run OWG, set the method argument to `owg`:

```bash
python python demo_parallel.py --method owg --n_episodes 50 --clutter_level low --seed 42 --lighting_mode easy
```


## Problem Setup

A UR5 robot with a Robotiq 2F-140 gripper must grasp a named target object from a cluttered pile and place it in a basket. The target is deliberately spawned at the bottom of the pile so it gets occluded by distractors.

**Environment:**
- PyBullet physics with Blender EEVEE rendering for photorealistic RGB-D
- 82 target objects + 313 distractors (household items with URDF meshes)
- Success = target physically lands in the basket (checked via PyBullet)

**Configurable conditions:**

| Flag | Options | Effect |
|------|---------|--------|
| `--clutter_level` | `low` / `medium` / `high` | 7-10 / 10-12 / 15 objects; high uses two-pass stacking |
| `--lighting_mode` | `easy` / `hard` | Matched PyBullet lighting vs random HDRI environments |
| `--renderer` | `blender` / `pybullet` | Photorealistic vs fast debug rendering |

**Rendering:** Blender runs as a background server via `robo_blender/`. During episodes, it renders RGB-D frames. After episodes, `.blend` files with keyframed animations are saved for offline video generation with `scripts/render_blend_to_mp4.py`.

---

## CLARO-Agent Method

CLARO-Agent is a VLM-driven agentic baseline that uses Gemini as a planner. It perceives the scene, reasons about occlusion, clears obstructors via pushing, and grasps the target.

**Key files:**

| File | Role |
|------|------|
| `claro/agent.py` | `ClaroAgent` class — the VLM conversation loop and tool dispatch |
| `claro/perception.py` | Scene perception: pointing models (Molmo/RoboRefer/VLM) + SAM3 segmentation |
| `claro/actions.py` | Manipulation execution: 6-DOF GraspGen grasps + push sweeps |
| `claro/prompts.py` | Prompt construction: system prompt, tool results, step info |
| `claro/models.py` | VLM API clients (Gemini, NVIDIA, OpenRouter) |
| `prompts/system_prompt.txt` | The system prompt defining available tools and strategy |

**How it works:**

1. Agent receives RGB image + task ("Grasp the {object}")
2. VLM decides a tool call: `perceive_scene`, `perceive_find_object`, `grasp_and_remove`, or `push`
3. Environment executes the tool, returns result + new image
4. Loop continues until target is in basket (success) or budget exhausted (fail)
5. Budget: 10 manipulation actions (perception is free)

---

## Installation

### 1. Conda Environment

```bash
conda create -n agentic_mqa python=3.9 -y
conda activate agentic_mqa
```

### 2. Core Dependencies

```bash
# PyTorch (CUDA 12.1)
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
    --index-url https://download.pytorch.org/whl/cu121

# Geometric extensions (must match torch + CUDA version)
pip install torch-scatter==2.1.2 torch-cluster==1.6.3 \
    -f https://data.pyg.org/whl/torch-2.3.1+cu121.html

# Core packages
pip install pybullet==3.2.6 numpy==1.26.4 scipy==1.13.1 \
    opencv-python==4.11.0.86 pillow==11.0.0 PyYAML==6.0.2

# Perception
pip install ultralytics==8.4.19          # SAM3
pip install transformers==4.57.6 accelerate==1.10.1 bitsandbytes==0.48.2

# VLM APIs
pip install google-genai==1.47.0 openai==2.24.0 httpx==0.28.1

# 3D / Grasping
pip install open3d==0.18.0 trimesh==4.6.4
```

### 3. GraspGen and PointNet2 (6-DOF grasp generation)

```bash
# PointNet2 CUDA ops (requires nvcc / CUDA toolkit)
cd third_party/pointnet2_ops
pip install .
cd ../..

# GraspGen
cd third_party/graspgen
pip install -e .
cd ../..
```

PointNet2 compiles CUDA kernels for ball query / grouping / sampling. Requires `nvcc` matching your PyTorch CUDA version. GraspGen installs additional dependencies (diffusers, hydra-core, spconv-cu120, etc.).

### 4. Blender (headless rendering)

Blender >= 4.4 is required. It is already installed system-wide at `/opt/blender/blender`. Set the environment variable before running experiments:

```bash
export BLENDER=/opt/blender/blender
export DISPLAY=:100   # Xvfb virtual display (already running on the cluster)
```

### 5. API Keys

Create `.env` in repo root. These are auto-loaded by `demo.py` at startup:
```
GOOGLE_API_KEY=<your-gemini-key>
OPENAI_API_KEY=<your-openai-key>      # Required for OWG (uses GPT-5.4)
NV_API_KEY=<nvidia-api-key>           # Optional: Gemini via NVIDIA proxy
XAI_API_KEY=<xai-key>                 # Optional: Grok models
OPENROUTER_API_KEY=<openrouter-key>   # Optional: OpenRouter models
```

### 6. Large Assets (not in git)

The following directories are required but too large for git. Contact Vineet to get a copy transferred directly.

| Directory | Size | Contents |
|-----------|------|----------|
| `owg_robot/assets/unified_objects/` | ~12 GB | Object meshes + URDFs (main set) |
| `owg_robot/assets/dtc_objects/` | ~21 GB | DTC object meshes + URDFs |
| `third_party/sam3/` | ~6.5 GB | SAM3 model weights |
| `checkpoints/graspgen/` | ~488 MB | GraspGen model weights |
| `table_textures_cache/` | ~1.3 GB | CCO table textures for Blender |

All of these are already in `.gitignore`. Once you have access, just place them in the expected paths.

### 7. Verify Installation

```bash
conda activate agentic_mqa
cd /data/vineet/CLARO-Robot
export DISPLAY=:100

# Quick check (imports only, no GPU needed)
python -c "from claro import ClaroAgent; print('OK')"

# Full test (1 episode, requires GPU + Blender + assets)
python demo.py --method claro --n_episodes 1 --only_ep 0 --seed 42
```

---

## Running Experiments

### Single Process

```bash
# 1 episode, CLARO method, high clutter (default), easy lighting
python demo.py \
    --method claro \
    --n_episodes 1 \
    --lighting_mode easy \
    --seed 42
```

### Parallel (recommended for benchmarks)

```bash
# 50 episodes across 8 workers, high clutter, hard lighting
python demo_parallel.py \
    --method claro \
    --n_workers 8 \
    --n_episodes 50 \
    --lighting_mode hard \
    --seed 7000000
```

### Key flags

| Flag | Default | Description |
|------|---------|-------------|
| `--method` | `claro`/`owg`/`thinkgrasp`/`graspmas` | Which method to run |
| `--n_episodes` | 50 | Total episodes |
| `--clutter_level` | `high` | `low`/`medium`/`high` spawn preset |
| `--lighting_mode` | `easy` | `easy`/`hard` |
| `--max_actions` | 10 | Manipulation budget per episode |
| `--seed` | random | Master seed (episode_seed = seed + 1000*ep) |
| `--model_name` | `gcp/google/gemini-3.1-pro-preview` | Planner VLM |
| `--n_workers` | 4 | Parallel workers (demo_parallel only) |
| `--occlusion_threshold` | 0.55 | Cutoff for clutter categorization |

### Benchmark Configuration

All fairness-critical settings live in a single file: **`config/benchmark.yaml`**

```yaml
# Shared (both methods use these)
max_actions: 10         # manipulation budget per episode
n_grasp_attempts: 2     # physical grasp retries per action
camera: ...             # identical perception for both

# Method-specific sections
claro:
  min_grasp_conf: 0.65
  n_6dof_attempts: 2
  ...

owg:
  n_grasp_generation: 4
  use_grasp_ranker: true
  ...
```

To change a shared setting (e.g., increase budget), edit only `config/benchmark.yaml` — both methods pick it up automatically. This ensures fair comparison between methods.

### Clutter Categorization

Clutter difficulty is determined **post-hoc** from the target object's measured occlusion after the scene settles — not from the spawn preset:

- **Low clutter**: target occlusion ≤ 55% (visible or partially occluded)
- **High clutter**: target occlusion > 55% (heavily buried)

The default spawn uses `--clutter_level high` (15 objects, two-pass stacking) to produce a mix of both categories naturally. The summary reports success rate for each:

```
  Clutter Breakdown (threshold=55%):
    Low  (occ ≤ 55%): 28/32 = 87.5%  (32 episodes)
    High (occ > 55%): 7/18 = 38.9%  (18 episodes)
```

Adjust the threshold with `--occlusion_threshold 0.55`.

### Reproducibility

Same `--seed` produces identical scenes, object selections, and spawn configurations. Episode seeds are deterministic: `episode_seed = base_seed + 1000 * episode_index`.

---

## Integrated Baselines

| Method | Flag | Grasping | VLM | Description |
|--------|------|----------|-----|-------------|
| CLARO | `--method claro` | 6-DOF GraspGen | Gemini | Our agentic method with perception + action tools |
| OWG | `--method owg` | 4-DOF GR-ConvNet | GPT | Open-World Grasping with SAM-based grounding |
| ThinkGrasp | `--method thinkgrasp` | 6-DOF GraspNet | GPT | Scene reasoning + targeted grasping |
| GraspMAS | `--method graspmas` | 6-DOF RAGT | GPT | Multi-agent system (observer/planner/coder) |

### GraspMAS Setup

GraspMAS requires additional dependencies:

```bash
pip install detectron2  # or: pip install 'git+https://github.com/facebookresearch/detectron2.git'
pip install shapely timm clip  # or: pip install 'git+https://github.com/openai/CLIP.git'
```

Model weights (place in `graspmas/weights/`):
- `swinbase_part_0a0000.pth` — VLPart SwinBase backbone
- `RAGT-3-3.pth` — RAGT grasp transformer

Contact vineet2104@github for access to the detectron2 fork and model weights.

GraspMAS-specific flags:
- `--graspmas_api_file` — Path to API key file (default: `api.key`)
- `--graspmas_max_round` — Max VLM reasoning rounds per step (default: 5)

---

## Adding Baselines

To add a new method (e.g., `mymethod`):

### 1. Create your method package

```
mymethod/
├── __init__.py
├── agent.py        # Your decision-making logic
└── ...             # Any other modules you need
```

### 2. Add a dispatch function in `demo.py`

```python
def run_episode_mymethod(demo, target_name, target_obj_id, base_path,
                         args, models_dict, initial_seg=None, log_file=None):
    """Run one episode using MyMethod."""
    from mymethod import run_episode
    return run_episode(...)
```

### 3. Register in the CLI

In `demo.py` `parse_args()`, add to choices:
```python
p.add_argument("--method", ..., choices=["claro", "mymethod"])
```

In the episode loop, add the dispatch:
```python
elif args.method == "mymethod":
    record = run_episode_mymethod(...)
```

Do the same in `demo_parallel.py` `parse_args()`.

### 4. Interface contract

Your method receives:
- `demo` — `RobotEnvUI` instance (access `demo.env` for PyBullet)
- `demo.env.camera.get_cam_img()` → `(rgb, depth, seg)` — RGB-D + segmentation
- `target_name` — string name of object to grasp
- `target_obj_id` — PyBullet body ID of target
- `base_path` — where to save episode outputs
- `models_dict` — loaded perception models (SAM, GraspGen, etc.)

Your method must return a dict with at minimum:
```python
{
    "status": "success" | "fail" | "error",
    "task_success": bool,
    "total_vlm_steps": int,
    "manipulation_actions": int,
    "grasp_attempts": int,
    "grasp_successes": int,
    "push_attempts": int,
    "push_successes": int,
    "objects_removed": list[str],
    "fail_reason": str | None,
}
```

### What NOT to modify

- `owg_robot/` — environment internals (shared across methods)
- `robo_blender/` — rendering backend
- `tools.py` — low-level manipulation primitives (you can import from here)
- `models.py` — VLM API clients (you can import from here)
- The environment setup logic in `demo.py` (object spawning, settling, success check)

Keep all method-specific code in your package folder. The demo scripts should remain a thin, consistent interface across all methods.

---

## Output Structure

```
rollouts/{method}_{timestamp}/
├── run_config.json
├── results.jsonl              # One JSON line per episode
├── summary.json
└── worker_N/                  # (parallel mode)
    └── ep_000_grasp_{object}/
        ├── selected_objects.json
        ├── *_video.mp4
        ├── *_scene.blend      # For offline rendering
        └── vlm_steps/         # Per-step logs (method-specific)
```

---

## Offline Video Rendering

Render `.blend` animation files to MP4:

```bash
python scripts/render_blend_to_mp4.py path/to/scene.blend \
    --camera thirdperson \
    --blender /data/sungsu/open-vocab-grasping/CLARO-Robot/blender-5.1.0-linux-x64/blender
```

Cameras: `thirdperson` (default), `topdown`, `side`.
