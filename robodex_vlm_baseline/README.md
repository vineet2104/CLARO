# RoboDexVLM Baseline

Faithful reproduction of **RoboDexVLM** (Liu et al., IROS 2025, [arXiv 2503.01616](https://arxiv.org/abs/2503.01616)) for the CLARO benchmark.

## Substitutions from the Original

| Component | Original | Ours | Reason |
|-----------|----------|------|--------|
| Grounding | LangSAM | LangSAM | Same (parity with ThinkGrasp) |
| Grasp generation | AnyGrasp (closed-source) | GraspGen | Unified 6-DoF module across all baselines |
| Replan + memory | Described in paper, NOT in released code | Implemented faithfully | See note below |
| Hardware | Inspire 5-finger hand + wrist camera | UR5 + Robotiq 2F-140 + top-down camera | Matches benchmark setup |

**Critical note:** The released `planner_client.py` is a single-shot open-loop pipeline with no replan or memory. We implement the closed-loop architecture described in the paper (§III-C): replanning on failure with textual memory of previous skill outcomes.

## Architecture

```
While budget > 0:
    1. Capture fresh RGB-D
    2. VLM call: skill-library prompt + memory → skill sequence
    3. Execute skills sequentially:
       - skill01(label): LangSAM text-prompted segmentation
       - skill02: GraspGen 6-DoF grasp on masked point cloud
       - skill04: Move to grasp pose (implicit in pipeline)
       - skill05: Grasp + lift (counts as 1 action)
       - skill06: Release at tray
       - skill08: Move home
    4. On ANY skill failure → break, replan with updated memory
    5. On success → done
```

## Usage

```bash
# Single episode test
python demo.py --method robodex_vlm --n_episodes 1 --seed 7000

# Full benchmark (100 episodes, parallel)
python demo_parallel.py --method robodex_vlm \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --output_dir rollouts/robodex_vlm_seed100_easy_100ep

# With Gemini planner (instead of GPT-5.4)
python demo_parallel.py --method robodex_vlm \
    --model_name "gcp/google/gemini-3.1-pro-preview" \
    --seed 100 --n_episodes 100 \
    --output_dir rollouts/robodex_vlm_gemini_seed100_easy_100ep
```

## Config

Settings in `config/benchmark.yaml` under `robodex_vlm:`:
- `vlm_model`: VLM model for planning (default: `openai/openai/gpt-5.4`)
- `max_memory_entries`: Max memory lines in VLM prompt (default: 20)
- `n_grasp_attempts`: Attempts per skill05 call (default: 1, handled by standard pipeline)

## Key Design Decisions

1. **Budget accounting**: Only `skill05` (grasp) counts against the 10-action budget. Perception skills are free.
2. **No push primitive**: The skill library has no non-prehensile decluttering — faithful to the paper.
3. **Memory format**: Bulleted text list of (skill, arg, outcome). Last 20 entries only.
4. **Occluder removal**: The VLM can decide to `skill01(occluder) → skill02 → ... → skill06` before targeting the actual object, but this is expensive on budget.
5. **Skills 03/07/09**: Not applicable to retrieval-from-clutter; logged as "SKIPPED" in memory.

## Files

```
robodex_vlm_baseline/
├── __init__.py          # Package exports
├── policy.py            # RoboDexVLMPolicy + run_robodex_vlm_episode
├── skill_prompt.py      # System prompt (verbatim from release, hardware adapted)
├── skill_parser.py      # parse_skill_sequence (verbatim from planner_client.py)
├── utils.py             # langsam_segment, graspgen_on_mask helpers
└── README.md            # This file
```
