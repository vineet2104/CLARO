# CLAUDE.md — Developer Reference

Technical reference for developers working on the CLARO codebase.

---

## Repository Structure

```
├── demo.py                 # Single-worker entry point
├── demo_parallel.py        # Multi-worker orchestrator (spawns demo.py subprocesses)
├── models.py               # Unified VLM router (Gemini, GPT, Qwen, xAI, OpenRouter)
├── tools.py                # Shared manipulation primitives (grasp, push, perception)
│
├── claro/                  # CLARO agent
│   ├── agent.py            #   ClaroAgent — VLM conversation loop + tool dispatch
│   ├── perception.py       #   Pointing models + SAM3 segmentation
│   ├── actions.py          #   6-DOF GraspGen grasps + push sweeps
│   ├── prompts.py          #   Prompt construction helpers
│   └── models.py           #   CLARO-specific VLM call wrappers
│
├── owg/                    # OWG baseline
│   ├── policy.py           #   OWG policy (grounding → planning → grasp ranking)
│   └── visual_prompt.py    #   Robust response parsing for non-GPT models
│
├── thinkgrasp/             # ThinkGrasp baseline
│   └── policy.py           #   LangSAM grounding → GraspNet → VLM scene reasoning
│
├── graspmas/               # GraspMAS baseline
│   ├── agent.py            #   GraspMAS episode runner
│   ├── planner.py          #   Multi-agent VLM (observer/planner/coder)
│   ├── llm.py              #   LLM interface for multi-agent calls
│   └── image_patch.py      #   VLPart detection + patch extraction
│
├── unograsp/               # UnoGrasp baseline
│   ├── agent.py            #   UnoGrasp episode runner
│   └── model.py            #   Finetuned Qwen2.5-VL inference
│
├── owg_robot/              # Shared simulation environment
│   ├── env.py              #   PyBullet world setup
│   ├── camera.py           #   RGB-D capture + Blender bridge
│   ├── robot.py            #   UR5 IK, joint control, gripper
│   ├── ui.py               #   RobotEnvUI — high-level env wrapper
│   └── objects.py          #   Object loading from URDF
│
├── robo_blender/           # Blender rendering pipeline
│   ├── server_launcher.py  #   Starts Blender subprocess
│   ├── client/             #   Socket client for scene updates
│   ├── server/             #   Blender-side bridge server
│   └── renderer.py         #   .blend export with keyframed animation
│
├── config/
│   ├── benchmark.yaml      #   Single source of truth for all experiment settings
│   └── pyb/                #   PyBullet-specific configs (OWG prompts, env defaults)
│
├── prompts/                # System prompts and task templates
├── scripts/                # Offline rendering, analysis scripts
├── third_party/            # SAM3, GraspGen, LangSAM, PointNet2
├── docs/                   # Documentation and experiment notes
└── paper/                  # LaTeX supplementary material
```

---

## Process Flow

```
demo_parallel.py
  └── spawns N × demo.py workers (subprocess)
        └── demo.py loads config/benchmark.yaml
              └── sets up RobotEnvUI (PyBullet + Blender)
                    └── dispatches by --method:
                          ├── claro  → ClaroAgent.step() loop
                          ├── owg    → RobotEnvUI.run_episode()
                          ├── thinkgrasp → RobotEnvUI.run_episode()
                          ├── graspmas   → run_graspmas_episode()
                          └── unograsp   → run_unograsp_episode()
```

---

## Configuration

**`config/benchmark.yaml`** is the single source of truth for fair comparison:

```yaml
max_actions: 10              # Shared manipulation budget
n_grasp_attempts: 2          # Physical retries per grasp action
```

Method-specific sections (`claro:`, `owg:`, `thinkgrasp:`, `graspmas:`, `unograsp:`) are only loaded by the corresponding method.

To change shared settings (budget, grasp retries, camera), edit only this file.

---

## VLM Routing (models.py)

`call_model()` dispatches based on model name prefix:

| Prefix | Function | API Key |
|--------|----------|---------|
| `gemini-*` | `request_gemini()` | `GOOGLE_API_KEY` |
| `gcp/*`, `nvidia/*`, `openai/*`, `aws/*` | `request_nvidia()` | `NV_API_KEY` |
| `grok-*` | `request_xai()` | `XAI_API_KEY` |
| `qwen/*`, `google/gemma-*` | `request_openrouter()` | `OPENROUTER_API_KEY` |
| Everything else | `request_gpt()` | `OPENAI_API_KEY` |

Default CLARO model: `gcp/google/gemini-3.1-pro-preview` → routes through NVIDIA gateway.

---

## Perception Stack (tools.py)

1. **Scene graph** (`perceive_scene_v2`): VLM lists objects → structured YAML
2. **Grounding** (`perceive_find_object`): Pointing model → pixel coords → SAM3 → masks
3. **Object matching**: SAM mask ↔ PyBullet segmentation overlap → body ID

## Manipulation Stack (tools.py)

1. **Grasp** (`execute_grasp_and_remove`): SAM mask → point cloud → GraspGen 6-DOF → rank by angle → execute → lift → basket
2. **Push** (`execute_push`): Ray-trace clear descent → close gripper → sweep 3–20 cm → lift

---

## Seed System

```
base_seed (--seed flag)
  └── episode_seed = base_seed + 1000 * episode_index
        ├── random.seed(episode_seed)
        ├── np.random.seed(episode_seed)
        └── spawn_seed = episode_seed + (attempt-1)*7
```

Same seed → identical experiments across runs. Each episode is independent.

---

## Rendering Pipeline

Blender runs as a separate process connected via socket:

1. `server_launcher.py` starts Blender with `server/bridge_server.py`
2. `client/bridge_client.py` sends scene updates (poses, textures)
3. Blender renders frames and returns images
4. After episode, `renderer.py` exports `.blend` with keyframed animation

Offline re-rendering: `python scripts/render_blend_to_mp4.py rollouts/claro_*/`

---

## Clutter & Lighting

### Spawn Presets (`--clutter_level`)

| Level | Objects | Two-Pass | Effect |
|-------|---------|----------|--------|
| `low` | 7–10 | No | Spread out, minimal occlusion |
| `medium` | 10–12 | No | Moderate pile |
| `high` (default) | 15 | Yes | Dense pile, heavy occlusion |

### Post-Hoc Clutter Categorization

Reported clutter category is based on **measured target occlusion** after settling:
- `low`: occlusion ≤ 60% | `high`: occlusion > 60%

### Lighting Modes

| Mode | Implementation |
|------|---------------|
| `easy` | Matched directional light |
| `hard` | Random indoor HDRI environment maps |

---

## CLARO Ablations

Run via `--ablation` flag:

| Ablation | Effect |
|----------|--------|
| `no_push` | Removes push tool from available actions |
| `no_memory` | Clears conversation history each step (no context) |
| `no_feedback` | Suppresses tool result feedback to VLM |
| `graspnet` | Replaces GraspGen with GraspNet for grasp generation |
| `gpt5` | Replaces Gemini with GPT-5.4 as planner |

---

## Worker Recycling

PyBullet leaks memory. `--max_eps_per_subprocess` (default: 15) causes workers to exit cleanly after N episodes. The orchestrator relaunches them with remaining episodes.

---

## Results Format

`results.jsonl` — one JSON object per line:

```json
{
  "episode": 0,
  "target_name": "ribbed candle",
  "target_occlusion": 0.0,
  "clutter_category": "low",
  "task_success": true,
  "grounding_hit": true,
  "status": "success",
  "manipulation_actions": 1,
  "grasp_attempts": 1,
  "grasp_successes": 1,
  "push_attempts": 0,
  "push_successes": 0,
  "method": "claro",
  "episode_seed": 7000000
}
```

`summary.json` — aggregate metrics per run (Grounding SR, Grasping SR, Task SR, Avg Action Steps, clutter breakdown).

---

## Common Issues

| Problem | Fix |
|---------|-----|
| `DISPLAY not set` | `export DISPLAY=:100` (needs Xvfb running) |
| Blender crashes on start | Check GPU drivers; use `--renderer pybullet` for debug |
| Target falls off table | Automatic retry (3 attempts with varied spawn seed) |
| VLM rate limit | Auto-retry with backoff; check `.env` keys |
| PyBullet memory leak | Use `demo_parallel.py` with `--max_eps_per_subprocess 15` |
