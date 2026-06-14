# Simulation Environment

## Overview

The CLARO benchmark environment is a physics-based robotic grasping simulator built on PyBullet with photorealistic Blender rendering. It evaluates open-vocabulary grasping methods on cluttered tabletop scenes where a robot must identify, reason about, and grasp a target object specified in natural language.

## Robot Platform

- **Arm**: Universal Robots UR5 (6-DOF industrial manipulator)
- **Gripper**: Robotiq 2F-140 (parallel-jaw, 140mm stroke)
- **Finger length**: 60mm
- **Workspace**: Tabletop within reach of the UR5, bounded by containment walls
- **Target zone**: A basket/tray where grasped objects are placed

## Perception

A single overhead RGB-D camera provides observations to all methods:

| Parameter | Value |
|-----------|-------|
| Resolution | 1024 × 1024 px |
| Field of view | 40° (vertical) |
| Position | (0.05, -0.52, 1.9) m — directly above the workspace |
| Look-at | (0.05, -0.52, 0.785) — center of table surface |
| Depth range | 0.2 – 2.0 m |

All methods receive the exact same RGB-D observation at each step. The camera is static and not controllable by the agent.

## Object Library

The benchmark uses a curated library of 395 household objects:

| Category | Count | Description |
|----------|-------|-------------|
| Target objects | 82 | Graspable objects suitable as task targets |
| Distractor objects | 313 | Additional objects for clutter |
| Unique categories | 280 | Broad diversity of shapes, sizes, materials |

After applying a size filter (max dimension ≤ 15cm for graspability), 60 objects are eligible as targets in any given run.

Objects span categories including: bottles, toys, electronics, food items, shoes, kitchenware, figurines, office supplies, tools, and more. Each object has a URDF model with realistic collision geometry and mass properties.

### Object Annotations

Each object is annotated with:
- `name`: Natural language display name (e.g., "small ceramic vase")
- `color`: Dominant color description
- `category`: Semantic category
- `role`: "target" or "distractor"
- `size_cm`: Bounding box dimensions (length, width, height)
- `graspable`: Whether the object is physically graspable by the gripper

## Scene Spawning

### Object Selection

For each episode, objects are selected using a seeded random number generator:
1. **One target** is randomly chosen from the filtered target pool (60 objects)
2. **N-1 distractors** are sampled from the distractor pool (313 objects)
3. Total objects per scene: configurable (default 15 for high clutter)

### Clutter Levels

| Level | Objects | Basket Scale | Two-Pass Spawn | Description |
|-------|---------|--------------|----------------|-------------|
| Low | 7–10 | 1.5× | No | Sparse, minimal occlusion |
| Medium | 10–12 | 1.0× | No | Moderate overlap |
| High | 15 | 1.0× | Yes | Dense packing with stacking |

The benchmark uses **high clutter** (15 objects, two-pass spawn) for all experiments to maximally stress-test methods.

### Two-Pass Spawning

Objects are spawned in two rounds to create realistic clutter:
1. **First pass**: Objects are dropped from random positions above the workspace with physics simulation, settling under gravity with moderate friction
2. **Second pass**: Additional objects are placed on top of the settled pile, creating natural stacking and occlusion

Between passes, the simulation runs until all objects reach a stable resting state. Objects that fall outside the workspace bounds are automatically removed.

### Physics Settle

After spawning, the simulation runs a "global settle" phase:
- 100 physics steps per object during spawning
- Wait-until-still check (velocity threshold) per object
- Final global settle of all objects simultaneously
- Out-of-bounds objects are removed post-settle

## Lighting Modes

Two lighting conditions are available, controlling the Blender rendering:

| Mode | Blender Preset | Description |
|------|----------------|-------------|
| Easy | `pybullet_match` | Flat ambient lighting, no shadows, matched to PyBullet's default rendering |
| Hard | `random_indoor_hdri` | Realistic indoor HDR environment maps with directional shadows, color casts, and varying intensity |

The lighting mode affects only the Blender-rendered RGB images shown to VLM models. The underlying PyBullet physics and segmentation are unaffected.

Additionally, the table texture is randomized per episode (seeded) from a library of wood/surface textures.

## Evaluation Protocol

### Seed-Based Reproducibility

All experiments use a deterministic seeding system:
- **Base seed**: 100 (constant across all methods)
- **Episode seed**: `base_seed + 1000 × episode_number`
- The episode seed controls: object selection, spawn positions, table texture, physics randomness

This guarantees that episode N produces the *identical* scene (same objects, same spawn, same clutter) regardless of which method is being evaluated. Direct per-episode comparison between methods is valid.

### Success Criteria

An episode is successful if and only if:
- The target object's position falls within the basket/tray bounding box
- Checked via PyBullet's `getBasePositionAndOrientation` after each manipulation action
- Spatial criteria: within ±15cm XY of tray center, between -5cm and +25cm Z relative to tray

### Occlusion-Based Clutter Categorization

Rather than relying on spawn parameters to define difficulty, each episode is categorized *post-spawn* based on measured target occlusion:

```
occlusion = 1 - (visible_pixels / full_pixels_alone)
```

Where:
- `visible_pixels`: area of the target in the current (cluttered) segmentation
- `full_pixels_alone`: area of the target rendered alone with all other objects hidden

| Category | Occlusion | Interpretation |
|----------|-----------|----------------|
| Low clutter | ≤ 55% | Target mostly visible, direct grasp feasible |
| High clutter | > 55% | Target heavily occluded, manipulation strategy needed |

### Action Budget

- **Maximum manipulation actions**: 10 per episode (grasp attempts + pushes that count)
- **Grasp retries per action**: 2 physical attempts with different grasp candidates
- **Perception calls**: Unlimited (do not consume budget)
- **Push actions**: Free for CLARO (do not count); count for other methods

### Episode Termination

An episode ends when any of the following occur:
1. Target object reaches the basket (success)
2. Manipulation budget exhausted (fail)
3. Policy returns "fail" action (fail)
4. Maximum idle perceptions reached — 6 consecutive perception calls without manipulation (fail)
5. Unrecoverable error (error)

## Rendering and Recording

### Blender Integration

The environment uses a Blender rendering bridge (`robo_blender/`) for:
- Photorealistic RGB images at each step (sent to VLM models)
- Video recording of full episodes (30 FPS)
- `.blend` scene files with robot motion keyframes for offline re-rendering

The Blender server runs as a subprocess, communicating with PyBullet via a socket protocol. It mirrors the PyBullet scene in real-time, applying materials, lighting, and camera settings.

### Outputs Per Episode

```
ep_XXX_grasp_<target>/
├── *_image.png           # Initial scene (Blender-rendered)
├── *_video.mp4           # Full episode video
├── *_scene.blend         # Blender scene with keyframed animation
├── *_log.log             # Full action log with VLM responses
├── *_task.json           # Task metadata (target, seed, occlusion)
├── selected_objects.json # Objects in scene
├── cam_capture/          # Per-step RGB, depth, state snapshots
└── inference_steps/      # VLM inference debug visualizations
```

## Hardware Requirements

The benchmark is designed for:
- **GPU**: 2× NVIDIA L40S (46GB each) — supports parallel workers
- **RAM**: ~80GB active usage with 4–8 parallel workers
- **Headless**: Xvfb on DISPLAY :100 for PyBullet/Blender rendering

Worker parallelism varies by method based on GPU memory requirements:
- CLARO: 8 workers / 2 GPUs
- OWG: 4 workers / 2 GPUs
- ThinkGrasp: 4 workers / 2 GPUs
