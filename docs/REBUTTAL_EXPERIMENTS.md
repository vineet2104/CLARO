# Rebuttal Experiments

All experiments use the standard benchmark infrastructure (`demo_parallel.py`), same seed (100), same 100-episode sequence, same 15-object high-clutter scenes. Results are compared against the baseline CLARO run (`rollouts/claro_seed100_easy_100ep`: Low 89.5%, High 88.6%).

**Environment:**
```bash
export DISPLAY=:100
PYTHON=/home/vineet/.conda/envs/agentic_mqa/bin/python
```

---

## 1. Open-Weight VLM as Planner (Qwen3-5 397B)

**Goal:** Show CLARO's architecture works with open-weight models, not just proprietary APIs.

**Model:** `nvidia/qwen/qwen3-5-397b-a17b` (Qwen3-5, 397B MoE / 17B active, Apache 2.0)  
**API:** NVIDIA Inference API (`NV_API_KEY`)

**Status:** Verified working ✓  
- Planner: produces valid JSON tool calls with coherent multi-step reasoning  
- Pointer: returns correct `{"found": true, "row": ..., "col": ...}` format  
- Tested on ep=4 (seed=100) — planning logic correct, only failed due to single-GPU OOM on SAM3

### Experiment 1a: Qwen3-5 Planner, Gemini Pointer

Swaps only the planner; grounding stays Gemini 3.1 Pro. Isolates planning quality.

```bash
$PYTHON demo_parallel.py --method claro \
    --model_name "nvidia/qwen/qwen3-5-397b-a17b" \
    --pointing_vlm_model "gcp/google/gemini-3.1-pro-preview" \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/claro_qwen3_planner_seed100_easy_100ep
```

**Expected outcome:** ~80-85% Task SR (comparable to GPT-5.4 ablation at 83.8%/78.2%).

### Experiment 1b: Qwen3-5 Planner + Pointer (Fully Open-Weight)

Swaps both planner AND pointer to Qwen3-5. No proprietary APIs needed.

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

**Expected outcome:** ~72-80% Task SR. Qwen pointer may struggle with complex referring expressions in high clutter (similar to Molmo backbone swap finding) but the large model size (397B) should mitigate this.

### Paper framing
- "CLARO's architecture is model-agnostic: replacing the proprietary Gemini planner with the open-weight Qwen3-5 yields X% Task SR, retaining Y% of full performance."
- If Exp 1b works: "CLARO can operate entirely with open-weight models, requiring no proprietary API access."
- Compare against Table 4 (GPT-5.4: 83.8/78.2) and supplementary (Molmo pointer: 83.2/75.4) to show a spectrum of backbone quality vs. performance.

### Notes
- Qwen3-5 is a reasoning model. Planner calls use `disable_thinking=False` (reasoning helps planning). Pointer calls also leave thinking enabled (helps judge object presence).
- Multi-GPU (`--n_gpus 2`) required to avoid CUDA OOM.
- Runtime: ~24 hours per 100-episode run with 4 workers.
- Cost: NVIDIA API pricing for Qwen3-5 is cheaper than Gemini — relevant for cost analysis.

---

## 2. (Placeholder) Additional Experiments

_Add new experiment sections here as they are designed._

---

## Running Notes

| Experiment | Output Dir | Status | Result |
|-----------|-----------|--------|--------|
| 1a: Qwen3 planner | `rollouts/claro_qwen3_planner_seed100_easy_100ep` | Ready to run | — |
| 1b: Qwen3 full | `rollouts/claro_qwen3_full_seed100_easy_100ep` | Ready to run | — |
