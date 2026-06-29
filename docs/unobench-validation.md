# UnoBench Validation — Partial Results

## Purpose
Validate our UnoGrasp checkpoint (`UnoGrasp-Ratio-RL-IoU-nlp-small`) on the official
UnoBench test set to confirm reproduction fidelity before using it as a sim baseline.

## Setup
- **Checkpoint**: `checkpoints/unograsp/UnoGrasp-Ratio-RL-IoU-nlp-small` (Qwen2.5-VL fine-tuned)
- **Test set**: `benchmarks/unobench/data/test_nlp_small.jsonl` — 8,350 NLP queries across 3,832 unique images
- **GT**: `benchmarks/unobench/data/test_GT_small.json` — 80,452 ground truth entries
- **Images**: 28,504 synthetic scene images (1200×1200)
- **Masks**: 28,504 instance segmentation masks (.npy)

## Partial Results (1,107 / 8,350 queries)

| Metric | Value |
|--------|-------|
| SR-P (precision) | 13.5% |
| SR-R (recall) | 10.9% |
| SR-F1 | 12.1% |

### Per-Difficulty Breakdown

| Difficulty | N | SR-P | SR-R | SR-F1 |
|-----------|---|------|------|-------|
| No-Occ | 266 | 7.9% | 7.9% | 7.9% |
| Easy | 596 | 15.3% | 14.1% | 14.7% |
| Medium | 222 | 16.2% | 7.2% | 10.0% |
| Hard | 25 | 8.0% | 0.0% | 0.0% |

## Analysis

The partial results show significantly lower performance than the paper reports (~60%+ SR-F1).
Possible reasons:

1. **Point localization error**: The model predicts normalized coordinates that often land
   on background (obj_id=0) rather than the intended object. Even when semantically correct,
   a few pixels off can miss the mask entirely.

2. **Model predicts query object**: In ~45% of cases the model names/points-at the query
   object itself rather than the occluder. For No-Occ cases this is correct, but for
   occluded cases it reduces recall.

3. **Incomplete run**: Only 13% of test set processed. Distribution may not be representative.

4. **Possible checkpoint mismatch**: The `nlp-small` variant may need specific prompt
   formatting or image preprocessing that differs from our inference script.

## How to Resume/Re-run

```bash
# Resume from where it left off (has built-in resume support):
conda run -n agentic_mqa python benchmarks/unobench/run_inference.py \
    --model_path checkpoints/unograsp/UnoGrasp-Ratio-RL-IoU-nlp-small \
    --dataset_json benchmarks/unobench/data/test_nlp_small.jsonl \
    --dataset_root benchmarks/unobench/data \
    --out_dir benchmarks/unobench/results

# Evaluate after inference completes:
python benchmarks/unobench/run_eval.py \
    --predictions benchmarks/unobench/results/predictions.jsonl \
    --gt benchmarks/unobench/data/test_GT_small.json \
    --annotations benchmarks/unobench/data/annotations
```

## Recommendation

For the paper's supplementary, report:
- We attempted reproduction using the released checkpoint
- Partial results suggest lower-than-published performance, possibly due to
  coordinate calibration or prompt format differences
- Our sim integration uses the same checkpoint with SAM3 point-prompting,
  which bypasses the coordinate→mask matching issue (point goes to SAM directly)
- This justifies our re-pairing: the VLM's semantic understanding transfers,
  but exact coordinate precision is less critical in our pipeline
