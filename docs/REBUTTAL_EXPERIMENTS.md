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

## 2. Segmentation Backbone Swap: OWG with SAM instead of SAM3

**Goal:** Test whether SAM3 gives OWG an unfair advantage over its original pipeline. OWG was designed with automatic SAM-based segmentation — our default uses SAM3 (Ultralytics). This experiment replaces SAM3 with the original SAM ViT-H to check if the upgrade matters.

**Background:**
- **OWG (default)**: SAM3 (`third_party/sam3/sam3.pt`) — automatic mask generation, newer model
- **OWG (this exp)**: Original SAM ViT-H (`facebook/sam-vit-huge`) — same automatic mask generation, older model
- **ThinkGrasp**: Already uses original SAM ViT-H via LangSAM — no change needed

**Implementation:** Added `--segmentation_model sam` flag. Uses `SegmentAnythingMarkGenerator` from `owg/markers/segmentor.py` wrapped with an adapter to match SAM3Segmentator's interface.

### Experiment 2a: OWG with Original SAM

```bash
$PYTHON demo_parallel.py --method owg \
    --segmentation_model sam \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/owg_sam_seed100_easy_100ep
```

**Baseline comparison:** OWG with SAM3 → 84% easy (Low 87.3%, High 78.9%)

**Expected outcome:** Slight drop (~2-5pp) since SAM3 produces better masks than original SAM, especially for small/occluded objects. If results are comparable, it confirms OWG's performance isn't primarily driven by the SAM3 upgrade.

### Paper framing
- If comparable: "OWG's performance is robust to the segmentation backbone version."
- If SAM3 is meaningfully better: "SAM3 provides X pp improvement over original SAM for automatic mask generation in cluttered scenes, benefiting all mask-based methods equally."

### Notes
- Original SAM ViT-H weights downloaded from HuggingFace (`facebook/sam-vit-huge`) on first use
- SAM ViT-H checkpoint is also at `checkpoints/grounded_sam/sam_vit_h_4b8939.pth` (already downloaded)
- ThinkGrasp already uses original SAM, so no separate experiment needed for it
- This flag only affects OWG; CLARO uses SAM3 for point-prompted segmentation (different use case)

---

## Running Notes

| Experiment | Output Dir | Status | Result |
|-----------|-----------|--------|--------|
| 1a: Qwen3 planner | `rollouts/claro_qwen3_planner_seed100_easy_100ep` | Ready to run | — |
| 1b: Qwen3 full | `rollouts/claro_qwen3_full_seed100_easy_100ep` | Ready to run | — |
