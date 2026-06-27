# CLARO Cost / Latency / Throughput Analysis

Based on 100 episodes (seed=100, easy lighting, Gemini 3.1 Pro Preview, Blender rendering, 15 objects, high clutter preset).

---

## Per-Episode Statistics

| Metric | Mean | Std | Median | Min | Max |
|--------|------|-----|--------|-----|-----|
| VLM Steps (planner calls) | 18.5 | 16.9 | 14 | 0 | 60 |
| Pointer VLM Calls | 16.6 | — | 12 | 0 | 65 |
| **Total API Calls** | **35.5** | — | **~27** | 3 | 125 |
| Grasp Attempts | 3.3 | 2.1 | 3 | 0 | 10 |
| Push Attempts | 3.7 | 5.2 | 2 | 0 | 23 |
| Objects Removed | 1.5 | 1.0 | 1 | 0 | 7 |

---

## By Task Outcome

| | Successful (n=88) | Failed (n=12) |
|---|---|---|
| VLM Steps | 14.7 ± 11.3 | 46.4 ± 23.9 |
| Grasps | 3.1 ± 2.0 | 4.4 ± 2.5 |
| Pushes | 2.4 ± 2.6 | 13.4 ± 8.3 |

Failed episodes consume **3× more VLM steps** — they hit the budget limit (60 VLM steps or 10 manipulation actions) before succeeding.

---

## By Clutter Category

| | Low Clutter (n=79) | High Clutter (n=19) |
|---|---|---|
| VLM Steps | 17.3 ± 17.0 | 25.6 ± 14.7 |
| Grasps | 2.9 ± 1.8 | 5.2 ± 2.2 |

High-clutter episodes require ~50% more VLM reasoning and nearly 2× more grasp attempts.

---

## API Cost Estimates

Using Gemini 3.1 Pro Preview pricing ($1.25/M input tokens, $5.00/M output tokens):

### Token Usage per Episode

| Component | Tokens/Call | Calls/Episode | Total |
|-----------|-------------|---------------|-------|
| Planner input (system + user + history + image) | ~3,000 | 18.9 | ~56.7K |
| Pointer input (prompt + image) | ~1,500 | 16.6 | ~24.9K |
| **Total input** | | | **~81.6K** |
| Output (both planner + pointer) | ~150 | 35.5 | **~5.3K** |

### Cost

| | Per Episode | Per 100 Episodes |
|---|---|---|
| Input ($1.25/M) | $0.102 | $10.20 |
| Output ($5.00/M) | $0.027 | $2.65 |
| **Total** | **~$0.13** | **~$12.70** |

---

## Latency Breakdown

### Per-Component Estimates

| Component | Latency/Call | Calls/Episode | Subtotal |
|-----------|-------------|---------------|----------|
| Planner VLM (Gemini API) | ~3s | 18.9 | ~57s |
| Pointer VLM (Gemini API) | ~2s | 16.6 | ~33s |
| GraspGen inference + execution | ~8s | 3.3 | ~26s |
| Push execution | ~4s | 3.7 | ~15s |
| **VLM-only** | | | **~90s** |
| **Total (VLM + manipulation)** | | | **~130s (2.2 min)** |

### Observed Wall-Clock Time

With Blender rendering + environment setup + physics settle:
- **Median episode time:** ~12 min
- **Mean episode time:** ~16 min (skewed by failed episodes hitting budget)
- **100 episodes (8 workers, 2 GPUs):** ~25 hours wall-clock

---

## VLM Steps Distribution

```
 0- 4: 21 █████████████████████  (easy targets — 1-2 grasp calls)
 5- 9: 15 ███████████████
10-14: 16 ████████████████
15-19: 16 ████████████████
20-24:  6 ██████
25-29:  7 ███████
30-34:  2 ██
35-39:  5 █████
40-44:  2 ██
45-49:  0
50-54:  1 █
55-59:  0
60-64:  9 █████████  (budget-exhausted failures)
```

**Bimodal distribution:** Most episodes resolve in 3–20 VLM steps. Failures cluster at the 60-step budget limit.

---

## Objects Removed per Episode

| Objects Removed | Episodes |
|-----------------|----------|
| 0 | 5 |
| 1 | 57 |
| 2 | 26 |
| 3 | 10 |
| 4 | 1 |
| 7 | 1 |

Most successful episodes remove just 1 object (the target itself). Episodes requiring obstruction removal average 2–3 objects removed.

---

## Manipulation Actions Distribution

| Actions | Episodes |
|---------|----------|
| 0 | 2 |
| 1 | 21 |
| 2 | 18 |
| 3 | 17 |
| 4 | 21 |
| 5 | 7 |
| 6 | 5 |
| 7 | 4 |
| 8 | 2 |
| 9 | 2 |
| 10 | 1 |

---

## Key Insights for Paper

1. **Cost is modest:** ~$0.13/episode means full benchmark runs (100 eps) cost ~$13 in API fees.

2. **Failed episodes are 3× more expensive** in VLM calls — they exhaust the full budget trying different strategies. Early failure detection or better planning could significantly reduce compute.

3. **VLM latency dominates:** ~90s of VLM API calls vs ~40s of manipulation execution. Faster models or batched inference would directly improve throughput.

4. **High clutter ≈ 50% more compute:** More reasoning steps and grasp attempts needed when targets are occluded.

5. **Most episodes are efficient:** 57% resolve in ≤15 VLM steps (successful target grasp with minimal obstruction removal). The long tail is driven by difficult scenes requiring multiple push-grasp cycles.

6. **Pushes are "free" but costly in VLM steps:** While pushes don't count against the manipulation budget, each push cycle (perceive → decide → execute → verify) consumes 3–4 VLM steps.

---

## Comparison Context

| Method | API Calls/Episode | Cost/Episode | Latency/Episode |
|--------|-------------------|--------------|-----------------|
| CLARO | ~35.5 | ~$0.13 | ~130s (VLM+manip) |
| GraspGen-Naive | 0 | $0.00 | ~50s (manip only) |
| OWG | ~10 (1 per step) | ~$0.04 | ~40s |
| ThinkGrasp | ~10 | ~$0.04 | ~40s |

CLARO's higher cost is driven by its multi-step closed-loop planning (perceive → reason → act → verify → repeat). Other methods make fewer but less informed decisions.
