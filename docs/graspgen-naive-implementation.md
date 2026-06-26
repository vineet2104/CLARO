# GraspGen-Naive Baseline

## Overview

GraspGen-Naive is a no-intelligence baseline that tests pure manipulation capability without any VLM reasoning, planning, or target awareness. It answers the question: **"How often does brute-force grasping succeed at retrieving a specific target from clutter?"**

The method repeatedly picks the most graspable object in the scene (by GraspGen confidence) and removes it, hoping to eventually grasp the target by chance.

---

## Method

At each step:

1. **Observe:** Get RGB-D + PyBullet segmentation buffer
2. **Identify objects:** Extract all visible object masks from seg buffer (≥100px)
3. **Random subset:** Randomly shuffle candidates, take up to 5 (no size bias)
4. **Score:** Run GraspGen on each candidate's point cloud → get grasp proposals + confidences
5. **Filter:** Keep grasps with approach angle ≤60° from vertical and above table surface
6. **Select:** Pick the object whose best feasible grasp has the highest confidence
7. **Execute:** Run `execute_grasp_and_remove()` — full pipeline with 2 retries + SAM re-perception
8. **Check:** If target is now in the basket → success. Otherwise repeat.
9. **Stop:** After `max_actions` (default 10) grasp attempts.

### Key Properties

- **No VLM:** Zero language model calls. No planning, no reasoning.
- **No target awareness:** The method does not know which object is the target. It just grasps whatever GraspGen is most confident about.
- **Unbiased selection:** Random subset of 5 objects evaluated each step — no preference for large or small objects.
- **Same grasp infrastructure:** Uses the same GraspGen 6-DOF pipeline, SAM3 re-perception, and `execute_grasp_and_remove` as CLARO.
- **Same budget:** 10 manipulation actions, same as all other methods.
- **`[GROUNDING]` logging:** Emits standard grounding log lines (will always be `match=False` unless the randomly-selected best-confidence object happens to be the target).

---

## What It Demonstrates

This baseline establishes a **manipulation-only lower bound**. Any method that uses VLM-guided perception and planning should significantly outperform this. Specifically:

| Comparison | What it shows |
|------------|---------------|
| CLARO vs GraspGen-Naive | Value of VLM planning + target-aware perception |
| OWG vs GraspGen-Naive | Value of VLM object selection with SAM markers |
| ThinkGrasp vs GraspGen-Naive | Value of LangSAM text-guided grounding |
| GraspGen-Naive Grasp SR | Raw manipulation capability of GraspGen in clutter |
| GraspGen-Naive Grounding SR | Should be ~0% (no target awareness) |

---

## Running Experiments

### Single episode (quick test)
```bash
python demo.py --method graspgen_naive --n_episodes 1 --seed 100 \
    --renderer pybullet --vis 0
```

### Full benchmark (20 episodes)
```bash
python demo_parallel.py --method graspgen_naive --seed 100 --n_episodes 20 \
    --lighting_mode easy --output_dir rollouts/graspgen_naive_seed100_easy_20ep
```

### Full benchmark (100 episodes)
```bash
python demo_parallel.py --method graspgen_naive --seed 100 --n_episodes 100 \
    --lighting_mode easy --output_dir rollouts/graspgen_naive_seed100_easy_100ep
```

### Notes on runtime
- Each step runs GraspGen on up to 5 objects (~3-5s each) + executes 1 grasp with up to 2 retries
- Typical episode: ~3-5 minutes (no VLM API latency)
- 100 episodes: ~5-8 hours with `demo_parallel.py` (4 workers)

---

## Expected Results

Based on initial testing (seed=100, 1 episode, high clutter with 15 objects):

- **Task SR:** Very low (~5-15%). The method must accidentally grasp the target among 15 objects within 10 attempts.
- **Grasp SR:** Moderate (~20-40%). GraspGen generates good grasps but dense clutter causes many mechanical failures.
- **Grounding SR:** ~0%. The method has no concept of "target" — it just grasps high-confidence objects.
- **Avg objects removed per episode:** 2-4 (depends on clutter density and object shapes).

The method will tend to repeatedly attempt the same objects if they consistently have the highest confidence but fail mechanically (e.g., flat objects, objects near table edges).

---

## Implementation Details

### Files Modified
- `demo.py`: Added `graspgen_naive` to `--method` choices, model loading block, `run_episode_graspgen_naive()` function, and dispatch in episode loop.
- `owg_robot/ui.py`: Added `graspgen_naive` to `RobotEnvUI` policy_type validation.

### Models Required
- **GraspGen** (`checkpoints/graspgen/graspgen_robotiq_2f_140.yml`): 6-DOF grasp generation
- **SAM3** (`third_party/sam3/sam3.pt`): Re-perception during grasp retries

### No additional models needed
Unlike other methods, GraspGen-Naive requires no VLM API keys, no language models, no pointing models, and no grounding models. It runs fully offline.

---

## Output Format

Standard `results.jsonl` entry:
```json
{
  "episode": 0,
  "target_name": "small ceramic vase",
  "target_occlusion": 0.0,
  "clutter_category": "low",
  "task_success": false,
  "status": "budget_exhausted",
  "total_vlm_steps": 0,
  "manipulation_actions": 10,
  "grasp_attempts": 10,
  "grasp_successes": 2,
  "push_attempts": 0,
  "push_successes": 0,
  "objects_removed": ["running shoe", "chocolate snack box"],
  "method": "graspgen_naive",
  "episode_seed": 100,
  "fail_reason": null
}
```

Note: `total_vlm_steps` is always 0 (no VLM used).
