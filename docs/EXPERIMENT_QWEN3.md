# Qwen3-5 Open-Weight VLM Experiments

## Model
- **Name**: `nvidia/qwen/qwen3-5-397b-a17b` (Qwen3-5 397B MoE, 17B active)
- **API**: NVIDIA Inference API (`NV_API_KEY`)
- **Open-weight**: Yes (Apache 2.0)

## Verified Working
- Planner role: Generates valid JSON tool calls with coherent reasoning ✓
- Pointer role: Returns `{"found": true, "row": ..., "col": ...}` format ✓
- Tested on ep=4 (red apple, seed=100) — planner logic was correct, 
  only failed due to CUDA OOM on SAM3 (single-GPU constraint, not model issue)

---

## Experiment 1: Qwen3-5 Planner (Gemini Pointer)

Swaps only the planner; grounding stays Gemini 3.1 Pro.
Isolates planning quality difference.

```bash
export DISPLAY=:100
PYTHON=/home/vineet/.conda/envs/agentic_mqa/bin/python

$PYTHON demo_parallel.py --method claro \
    --model_name "nvidia/qwen/qwen3-5-397b-a17b" \
    --pointing_vlm_model "gcp/google/gemini-3.1-pro-preview" \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/claro_qwen3_planner_seed100_easy_100ep
```

**Expected**: Comparable to GPT-5.4 ablation (~78-84% SR) — tests whether 
an open-weight model can plan as effectively as Gemini for this task.

---

## Experiment 2: Qwen3-5 Planner + Pointer (Full Open-Weight)

Swaps both planner AND pointer to Qwen3-5.
Shows whether CLARO works entirely with open-weight models (no proprietary APIs).

```bash
$PYTHON demo_parallel.py --method claro \
    --model_name "nvidia/qwen/qwen3-5-397b-a17b" \
    --pointing_vlm_model "nvidia/qwen/qwen3-5-397b-a17b" \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/claro_qwen3_full_seed100_easy_100ep
```

**Expected**: Lower than Exp 1 (~70-80%) — Qwen pointer may struggle with 
complex referring expressions in high clutter (same issue as Molmo-7B-D but 
likely less severe given 397B scale).

---

## Quick Test (single episode, single GPU)

For validation before committing to full runs:

```bash
$PYTHON demo.py --method claro \
    --model_name "nvidia/qwen/qwen3-5-397b-a17b" \
    --pointing_vlm_model "gcp/google/gemini-3.1-pro-preview" \
    --seed 100 --only_ep 3 \
    --verbose 1 --renderer pybullet \
    --output_dir /tmp/claro_qwen3_quicktest
```

Note: Single-GPU runs may OOM on SAM3 if GraspGen is also loaded. Use 
`--n_gpus 2` in parallel mode to avoid this.

---

## Paper Framing

- "CLARO's architecture is model-agnostic: replacing the proprietary Gemini 
  planner with the open-weight Qwen3-5 (397B MoE) yields X% Task SR, 
  retaining Y% of full performance."
- If Exp 2 works well: "CLARO can operate entirely with open-weight models, 
  requiring no proprietary API access."
- Compare with Table 4 ablation (GPT-5.4 planner): shows a spectrum of 
  planner quality vs. performance.

---

## Notes

- Qwen3-5 is a reasoning model (has thinking tokens). The planner calls 
  use `disable_thinking=False` (reasoning helps planning). The pointer 
  calls use `disable_thinking=False` too (helps avoid false positives).
- The `reasoning_content` fallback in `request_nvidia` handles cases where 
  Qwen puts output in the reasoning field.
- Cost: NVIDIA API pricing for Qwen3-5 is significantly cheaper than 
  Gemini/GPT — relevant for the cost analysis.
