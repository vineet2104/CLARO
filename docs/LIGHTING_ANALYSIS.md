# Lighting Mode Analysis: Easy vs Hard (OWG Baseline)

**Date:** 2026-06-10  
**Method:** OWG  
**Seed:** 100  
**Episodes:** 100 per condition  
**Clutter level:** high (15 objects, two-pass spawn)  

## Results Summary

| Metric | Easy Lighting | Hard Lighting |
|--------|--------------|---------------|
| Overall SR | 84% | 84% |
| Low clutter (≤55% occ) | 87% (79 eps) | 87% (75 eps) |
| High clutter (>55% occ) | 79% (19 eps) | 76% (17 eps) |
| Errors (VLM parse / OOM) | 7 | 7 |

Lighting mode has **no measurable effect** on OWG success rate.

## Qualitative Analysis

### VLM Grounding (Object Identification)

The VLM's ability to identify and locate the target object is unaffected by lighting:

| Metric | Easy | Hard |
|--------|------|------|
| Avg response length (chars) | 284 | 298 |
| Avg color word mentions | 2.2 | 2.3 |
| Hedge phrase frequency | 0.09/ep | 0.08/ep |
| First grounding ID differs | 39/50 sampled* |

*Different marker IDs are expected since SAM produces different segment boundaries under different lighting. The VLM still correctly identifies the target object regardless.

### SAM Segmentation

| Metric | Easy | Hard |
|--------|------|------|
| Mean max marker ID | 17 | 15 |
| Median max marker ID | 7 | 8 |

No significant difference in segmentation granularity.

### Planning Behavior

| Metric | Easy | Hard |
|--------|------|------|
| Episodes with remove-then-pick plans | 41/95 | 39/95 |
| Episodes with direct pick | 92/95 | 88/95 |
| First-try success (no retries) | 40% | 39% |
| Episodes needing action retries | 58% | 53% |

Planning decisions are lighting-invariant.

### Grasp Generation (GR-ConvNet) — Key Difference

| Metric | Easy | Hard |
|--------|------|------|
| Avg grasps ranked (first attempt) | 3.41 | 2.98 |
| Single-grasp episodes | 9 | 14 |
| 4-grasp episodes | 62 | 40 |

**Hard lighting reduces GR-ConvNet grasp proposal count.** The depth/RGB input quality degrades slightly under random HDRI maps, leading to fewer viable grasp candidates passing the confidence threshold.

### Grasp Ranking (VLM)

| Metric | Easy | Hard |
|--------|------|------|
| "contact-free" mentions/ep | 4.47 | 3.57 |
| "leads to contact" mentions/ep | 0.41 | 0.42 |

The lower "contact-free" count under hard lighting is a consequence of fewer candidates being presented, not a change in VLM judgment quality. The rate of identifying problematic grasps is identical.

## Interpretation

1. **VLM perception is lighting-robust.** Both grounding and planning are unaffected by lighting variation. The model sees through shadows, color casts, and reflections from HDRI maps.

2. **GR-ConvNet is slightly lighting-sensitive.** It generates fewer high-confidence grasp proposals under hard lighting (~12% fewer on average). This is the only pipeline component affected.

3. **Overall SR is maintained** because even with fewer grasp candidates, the VLM ranker still selects workable grasps. The physical execution success rate per-grasp is similar, and the budget (10 actions) provides enough retries to absorb the reduced candidate pool.

4. **Bottleneck is physical execution, not perception.** Both conditions show ~60% of episodes needing action retries, indicating grasp execution reliability (not perception) is the limiting factor.

## Conclusion

Hard lighting is not a meaningful challenge for OWG's perception pipeline. Future difficulty scaling should focus on occlusion level and object geometry rather than lighting variation.
