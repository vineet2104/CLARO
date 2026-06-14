# Benchmark Results

All experiments: seed 100, 100 episodes, 15 objects per scene, occlusion threshold 0.55.

## Results Table

| Method     | Lighting | Overall | Low Clutter | High Clutter | Errors | Rollout Directory                              |
|------------|----------|---------|-------------|--------------|--------|------------------------------------------------|
| CLARO      | easy     | 88%     | 89%         | 95%          | 0      | `rollouts/claro_seed100_easy_100ep/`           |
| CLARO      | hard     | 86%     | 89%         | 84%          | 0      | `rollouts/claro_seed100_hard_100ep/`           |
| OWG        | easy     | 84%     | 87%         | 79%          | 7      | `rollouts/owg_seed100_easy_100ep/`             |
| OWG        | hard     | 83%     | 87%         | 74%          | 7      | `rollouts/owg_seed100_hard_100ep/`             |
| ThinkGrasp | easy     | 74%     | 73%         | 76%          | 0      | `rollouts/thinkgrasp_seed100_easy_100ep/`      |
| ThinkGrasp | hard     | 77%     | 77%         | 76%          | 0      | `rollouts/thinkgrasp_seed100_hard_100ep/`      |

## Configuration

- **Seed**: 100 (episode_seed = 100 + 1000 * episode_number)
- **Episodes**: 100 per experiment
- **Objects**: 15 per scene (high clutter spawn)
- **Occlusion threshold**: 0.55 (<=55% = low clutter, >55% = high clutter)
- **Max actions**: 10 manipulation actions per episode
- **Renderer**: Blender (videos + .blend files saved)
- **GPUs**: 2x NVIDIA L40S (46GB each)
- **Workers**: OWG=4, CLARO=8, ThinkGrasp=4

## Models

- **CLARO**: gcp/google/gemini-3.1-pro-preview (planner + pointer)
- **OWG**: gpt-5.4 (grounder + planner + grasp ranker)
- **ThinkGrasp**: gpt-5.4 (scene analysis + action selection)

## Key Findings

1. **CLARO leads overall** (+4pp over OWG, +12pp over ThinkGrasp on easy; +3pp/+9pp on hard)
2. **CLARO dominates high clutter** — 95% easy / 84% hard vs OWG 79%/74% and ThinkGrasp 76%/76%
3. **ThinkGrasp is clutter/lighting insensitive** — flat ~76% regardless of condition
4. **Hard lighting has minimal impact** — no method drops more than 2-3pp
5. **CLARO has zero errors** across all 200 episodes; OWG has 7 per experiment (VLM parse failures)
6. **ThinkGrasp has zero errors** (with 4 workers) but high fail rate (grasp execution failures)

## Rollout Directory Structure

Each rollout directory contains:
```
rollouts/<method>_seed100_<lighting>_100ep/
├── worker_0/
│   ├── results.jsonl          # Per-episode results
│   ├── worker.log             # Worker stdout/stderr
│   └── ep_XXX_grasp_<target>/
│       ├── *_image.png        # Initial scene image
│       ├── *_video.mp4        # Episode video
│       ├── *_scene.blend      # Blender scene file
│       ├── *_log.log          # Episode action log
│       ├── *_task.json        # Task metadata
│       ├── selected_objects.json
│       ├── cam_capture/       # Per-step RGB/depth/state
│       └── inference_steps/   # VLM inference visualizations
├── worker_1/
│   └── ...
└── ...
```
