# CLARO Ablation Studies

This document describes the 5 ablation modes available for the CLARO method, controlled via the `--ablation` flag. Each ablation isolates a specific component to measure its contribution to task performance.

All ablations use **seed 100** and the default spawn settings (`--clutter_level high`, 15 objects, two-pass spawn) to match the baseline CLARO runs. Post-hoc clutter categorization (low/high based on measured target occlusion at threshold 55%) applies identically.

---

## Usage

```bash
# Single episode (quick test)
python demo.py --method claro --ablation <name> --seed 100 --n_episodes 1

# Full benchmark (100 episodes, parallel)
python demo_parallel.py --method claro --ablation <name> --seed 100 --n_episodes 100 \
    --lighting_mode easy --output_dir rollouts/claro_ablation_<name>_seed100_easy_100ep
```

Available ablation names: `no_push`, `no_memory`, `no_feedback`, `graspnet`, `gpt5`

---

## Ablation 1: `no_push` — Without Non-Prehensile Motion

**What it tests:** How does CLARO perform without the push tool? Measures the contribution of non-prehensile manipulation (lateral pushing) to task success.

**Implementation:**
- Loads an alternate system prompt (`prompts/system_prompt_no_push.txt`) that completely removes the push tool definition, budget explanation about pushes being free, and all strategy references to pushing.
- The VLM only sees 3 tools: `perceive_scene`, `perceive_find_object`, `grasp_and_remove`.
- If the VLM somehow still outputs a push call (shouldn't happen with the modified prompt), it is treated as a parse error and the step is retried.
- All grasp_and_remove calls count against the 10-action budget (same as baseline).

**Expected impact:** The agent can only declutter by grasping and removing obstructors, consuming budget that could otherwise be spent on the target. Performance should degrade especially in high-clutter scenarios where pushes are an efficient free action.

```bash
python demo_parallel.py --method claro --ablation no_push --seed 100 --n_episodes 100 \
    --lighting_mode easy --output_dir rollouts/claro_ablation_no_push_seed100_easy_100ep
```

---

## Ablation 2: `no_memory` — Without Long-Term Memory

**What it tests:** How does CLARO perform without multi-turn conversation history? Measures the contribution of episodic memory (seeing all previous images, VLM responses, and context) to planning quality.

**Implementation:**
- The VLM planner is called with `extra_messages=None` — no conversation history is sent.
- Each VLM call only sees: the system prompt + the current user prompt (with tool results) + the current image.
- The conversation is still logged internally for diagnostics, but never provided to the model.
- Tool results from the previous step ARE included in the user prompt (closed-loop feedback is preserved).

**Expected impact:** Without seeing previous images and its own reasoning history, the VLM loses track of what it has already tried, which objects have been moved, and its overall plan. Performance should degrade especially in multi-step episodes requiring strategic planning.

```bash
python demo_parallel.py --method claro --ablation no_memory --seed 100 --n_episodes 100 \
    --lighting_mode easy --output_dir rollouts/claro_ablation_no_memory_seed100_easy_100ep
```

---

## Ablation 3: `no_feedback` — Without Closed-Loop Planning

**What it tests:** How does CLARO perform without receiving the output/result of each tool call? Measures the contribution of action feedback (success/failure signals, scene graphs, perception results) to decision quality.

**Implementation:**
- On subsequent turns (step > 1), the user prompt does NOT include the `TOOL RESULT` block. The VLM only sees:
  - Task reminder ("Grasp the X and place it in the basket")
  - Step info (budget remaining, last tool name)
  - Warnings (if any)
- The VLM **does** receive full conversation history (previous images + its own outputs). It can compare images visually to infer what happened, but gets no explicit textual feedback.
- Perception results (scene graphs, marker IDs) are never surfaced — the agent must rely on visual comparison between sequential images.

**Expected impact:** Without knowing whether actions succeeded or what perception found, the VLM must infer outcomes from visual differences alone. This tests whether the structured feedback loop is necessary or if the VLM's visual reasoning suffices.

```bash
python demo_parallel.py --method claro --ablation no_feedback --seed 100 --n_episodes 100 \
    --lighting_mode easy --output_dir rollouts/claro_ablation_no_feedback_seed100_easy_100ep
```

---

## Ablation 4: `graspnet` — GraspNet Instead of GraspGen

**What it tests:** How does the choice of grasp generator affect performance? Replaces CLARO's default GraspGen (custom 6-DOF generator trained on the Robotiq 2F-140 gripper) with GraspNet (used by ThinkGrasp and UnoGrasp baselines).

**Implementation:**
- At model loading time, loads `Graspnet()` from `thinkgrasp/grasp_detetor.py` instead of `GraspGenSampler`.
- During grasp execution, uses the same pipeline as ThinkGrasp:
  1. SAM mask → robot-frame point cloud via `env.get_obs(pointcloud=True)`
  2. Crop to mask, filter invalid points
  3. Build Open3D point cloud with colors (`np.ascontiguousarray`, `float64`)
  4. `graspnet.grasp_detection(pcd, None)` under `torch.no_grad()`
  5. Take top 2 candidates → `env.put_grasps_in_tray_6dof(poses=...)`
- The VLM planner, perception stack, push actions, and all other components remain identical.

**Expected impact:** Isolates the grasp generator's contribution. GraspGen was trained specifically for the Robotiq gripper in this environment; GraspNet is more general. Differences in SR reveal how much grasp quality matters vs. planning quality.

```bash
python demo_parallel.py --method claro --ablation graspnet --seed 100 --n_episodes 100 \
    --lighting_mode easy --output_dir rollouts/claro_ablation_graspnet_seed100_easy_100ep
```

---

## Ablation 5: `gpt5` — GPT-5.4 Instead of Gemini 3.1 Pro

**What it tests:** How does the choice of VLM planner affect performance? Replaces Gemini 3.1 Pro Preview (default) with OpenAI GPT-5.4 for all planning decisions.

**Implementation:**
- The planner model name is overridden to `openai/openai/gpt-5.4` (routed via NVIDIA API using `NV_API_KEY`).
- Only the **planner** VLM is changed — the pointer/grounding model (`--pointing_vlm_model`) remains Gemini for fair comparison of planning ability.
- All perception, manipulation, and grasp components remain identical.

**Expected impact:** Tests whether a different frontier VLM makes better planning decisions (tool choice, obstacle identification, strategy). Both models see the same system prompt and tool definitions.

**Requirements:** `NV_API_KEY` must be set in `.env` with access to `openai/openai/gpt-5.4` via NVIDIA inference API.

```bash
python demo_parallel.py --method claro --ablation gpt5 --seed 100 --n_episodes 100 \
    --lighting_mode easy --output_dir rollouts/claro_ablation_gpt5_seed100_easy_100ep
```

---

## Metrics Reported

All ablations produce the standard `results.jsonl` and `summary.json` with:

| Metric | Description |
|--------|-------------|
| **Task SR (overall)** | Fraction of episodes where target was placed in basket |
| **Task SR (low clutter)** | SR for episodes with target occlusion ≤ 55% |
| **Task SR (high clutter)** | SR for episodes with target occlusion > 55% |
| **Avg VLM steps** | Mean number of VLM calls per episode |
| **Avg manipulation actions** | Mean grasp attempts per episode |
| **Grasp SR** | Fraction of grasp attempts that succeeded |
| **Push attempts/successes** | Push usage (0 for `no_push` ablation) |

---

## Comparison with Baseline

The baseline CLARO results are in:
- `rollouts/claro_seed100_easy_100ep/` — easy lighting, 88% SR
- `rollouts/claro_seed100_hard_100ep/` — hard lighting, 86% SR

All ablations use the same seed (100) so episodes have identical object selections, spawn positions, and target assignments. Differences in SR are attributable solely to the ablated component.

---

## Implementation Details

The `--ablation` flag is implemented cleanly with conditional checks:

1. **`demo.py`**: Adds `--ablation` argument, passes through to `run_episode_claro()`.
2. **`demo_parallel.py`**: Adds same flag, forwards to worker commands.
3. **`claro/agent.py` (`ClaroAgent.__init__`)**: Accepts `ablation` kwarg, loads alternate system prompt for `no_push`.
4. **`claro/agent.py` (`call_vlm_for_action`)**: Skips conversation history for `no_memory`.
5. **`claro/agent.py` (`build_user_prompt`)**: Skips tool result block for `no_feedback`.
6. **`claro/agent.py` (`_dispatch_tool`)**: Rejects push calls for `no_push`.
7. **`claro/agent.py` (`_handle_grasp`)**: Routes to `_execute_grasp_graspnet()` for `graspnet`.
8. **`demo.py` (`run_episode_claro`)**: Overrides model name for `gpt5`.
9. **`demo.py` (model loading)**: Loads GraspNet instead of GraspGen for `graspnet`.

No existing workflows are affected — `--ablation` defaults to `None` and all code paths are guarded by `if self.ablation == "..."` checks.
