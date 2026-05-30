# CLARO: VLM Agentic System for Open-Vocab Grasping

An agentic robotic grasping system that uses **Gemini 3.1 Pro** as a planner VLM to grasp a target object in an extremely cluttered tabletop scene. The agent perceives the scene, reasons about occlusion, strategically clears obstructors, and grasps the target — placing it in a basket.

## Overview

- **Simulator**: UR5 + Robotiq 2F-140 gripper in PyBullet with Blender EEVEE rendering
- **Object set**: 82 target objects + 313 distractors from the evaluation pool (`object_annotations_eval.json`)
- **Scene**: 15 objects spawned in a cluttered pile; the target (always from the target set) is placed first so it settles at the bottom and gets occluded
- **Task**: "Grasp the {object}" — success = target object ends up in the basket (checked via PyBullet AABB after every manipulation step)
- **Agent**: Conversational multi-turn loop; full conversation history preserved across turns
- **Budget**: 10 manipulation actions (grasp + push); perception is free

## Tools

| Tool | Description | Budget Cost |
|------|-------------|-------------|
| `perceive_scene` | VLM generates a rich YAML scene graph (names, descriptions, spatial relations) | Free |
| `perceive_find_object(name)` | Grounding model + SAM3 → precise marker IDs for manipulation | Free |
| `grasp_and_remove(id)` | 6-DOF GraspGen grasp → place in basket | 1 action |
| `push(id, direction, distance)` | Closed-gripper sweep to clear obstructors | 1 action |

## Quick Start

### Prerequisites

The project shares infrastructure with Agentic MQA (symlinked). Ensure:

1. **Conda environment** `agentic_mqa` is set up (Python 3.9, PyTorch, etc.)
2. **Object assets** are downloaded (`python scripts/download_assets.py` in Agentic_MQA)
3. **Model weights** (SAM3, GraspGen, RoboRefer) are in place
4. **Blender** ≥ 4.4 installed at `$HOME/blender/blender`
5. **API keys** in `.env` (symlinked from Agentic_MQA)

### Single-Process Run

```bash
conda activate agentic_mqa
cd /data/vineet/CLARO-Robot

# Quick test (1 episode)
PYTHONDONTWRITEBYTECODE=1 BLENDER=$HOME/blender/blender DISPLAY=:100 \
CUDA_VISIBLE_DEVICES=0 python demo.py --n_episodes 1 --only_ep 0 --vis 1

# Full 50-episode benchmark
./run.sh
```

### Parallel Run (6 workers)

```bash
./run_parallel.sh
```

### CLI Reference

```
python demo.py [OPTIONS]

Key flags:
  --n_episodes N          Number of grasping episodes (default: 50)
  --n_objects N           Objects per scene (default: 15)
  --max_actions N         Manipulation budget per episode (default: 10)
  --model_name MODEL      Planner VLM (default: gcp/google/gemini-3.1-pro-preview)
  --pointing_model TYPE   Pointer: vlm|roborefer|molmo (default: vlm)
  --pointing_vlm_model M  VLM for pointing (default: gcp/google/gemini-3.1-pro-preview)
  --renderer TYPE         pybullet|blender (default: blender)
  --lighting_mode MODE    easy|hard (default: easy)
  --seed N                Master seed for reproducibility
  --only_ep N             Run single episode for debugging
  --vis 0|1              Blender visualization (default: 1)
```

## Architecture

```
demo.py                 # Main entry point: conversational agentic loop
demo_parallel.py        # Multi-worker orchestrator (spawns demo.py subprocesses)
prompts/
  system_prompt.txt     # System prompt defining tools + strategy
models.py               # VLM API routing (Gemini/OpenAI/NVIDIA)
tools.py                # Perception + manipulation tool implementations

# Symlinked from Agentic_MQA:
owg_robot/              # PyBullet robot env, camera, object loading
robo_blender/           # Blender EEVEE rendering backend
third_party/            # SAM3, GraspGen, RoboRefer
config/                 # PyBullet env config
checkpoints/            # Model weights
owg/                    # Utility library
grasp_gen/              # GraspGen inference server
```

## Data Flow — One Episode

```
1. Load object_annotations_eval.json
   → Pick 1 target (role='target') + 14 distractors (role='distractor')
   → Target spawned FIRST (settles at bottom, gets occluded)

2. PyBullet scene setup
   → Containment walls for spawn → remove walls → physics settle
   → Blender rendering enabled

3. Find target_obj_id by name match in env.obj_ids
   → Compute occlusion stats

4. Agentic loop (conversational):
   ┌─ Step 1: Task prompt + initial image → VLM
   │  VLM calls perceive_scene → scene graph returned
   ├─ Step 2: Scene graph result + image → VLM
   │  VLM calls perceive_find_object("obstructor") → marker IDs
   ├─ Step 3: Grounding result + image → VLM
   │  VLM calls push(id=2, direction="left") → scene changes
   │  → Check: is target in basket? No → continue
   ├─ Step 4: Push result + new image → VLM
   │  VLM calls perceive_find_object("target object") → found!
   ├─ Step 5: Grounding result + image → VLM
   │  VLM calls grasp_and_remove(id=1) → target grasped!
   │  → Check: is target in basket? YES → SUCCESS!
   └─ Done.

5. Record result to results.jsonl
```

## Output Structure

```
rollouts/claro_YYYYMMDD_HHMMSS/
├── run_config.json
├── results.jsonl            # One JSON line per episode
├── summary.json             # Aggregate success rate + stats
└── ep_000_grasp_baby_spoon/
    ├── selected_objects.json
    ├── ep_000_grasp_baby_spoon_task.json
    ├── ep_000_grasp_baby_spoon_log.log
    ├── ep_000_grasp_baby_spoon_video.mp4
    └── vlm_steps/
        ├── system_prompt.txt
        ├── step_1_img1.png
        ├── step_1_prompt.txt
        ├── step_1_response.json
        ├── step_1_scene_graph.yaml
        ├── step_1_img2.png          # Scene graph overlay (debug)
        ├── step_2_point.png         # Pointing model output
        ├── step_2_seg.png           # SAM3 segmentation
        └── ...
```

## Success Metric

**Task success** = target object's (x, y) position is within the tray/basket AABB in PyBullet. Checked after every manipulation action (grasp or push). This is a hard physical check — the object must actually be in the basket, not just grasped.

## Key Design Decisions

1. **Target from target set only**: The grasping target is always chosen from `role='target'` entries in `object_annotations_eval.json` (82 objects). Distractors fill the rest of the scene.

2. **Target spawned first**: Ensures it settles at the bottom of the pile and gets naturally occluded by later-spawned distractors.

3. **Basket always present**: The basket/tray is always spawned (unlike Agentic_MQA where it was optional).

4. **Physical success check**: After every manipulation step, we check PyBullet's AABB to see if the target landed in the basket. No self-reported "done" from the agent.

5. **No answer_question tool**: Unlike Agentic_MQA, there's no explicit "answer" step. The episode succeeds when the physical check passes, or fails when the budget runs out.

6. **Conversational format**: Full conversation history is passed to the VLM each turn (images + text), giving it memory of earlier scene states.

## Reproducibility

- `--seed` sets `base_seed`, saved in `run_config.json`
- `episode_seed = base_seed + 1000 * ep`
- Same seed → identical scenes, target selection, spawn order

## Relationship to Agentic_MQA

CLARO shares infrastructure with [Agentic_MQA](../Agentic_MQA/) via symlinks:
- Robot environment, camera, physics (`owg_robot/`)
- Blender rendering backend (`robo_blender/`)
- Perception tools: SAM3, RoboRefer/Molmo, scene-graph VLM (`tools.py`)
- Manipulation: GraspGen 6-DOF grasping, push (`tools.py`)
- VLM API routing (`models.py`)
- Object assets and annotations (`owg_robot/assets/`)

What's new/different in CLARO:
- Task: grasping (not visual QA)
- Success metric: physical basket check (not answer comparison)
- No question types, no A/B markers, no answer_question tool
- Simplified system prompt focused on grasping strategy
- Target always from target set, always most occluded
