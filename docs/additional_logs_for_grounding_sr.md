# Grounding Success Rate — Logging & Evaluation

## Metric Definition

**Grounding SR** measures whether a method correctly identifies and locates the
target object in the scene, independent of whether the subsequent grasp succeeds.

```
Grounding SR = (# episodes with at least one correct target grounding) / (# total episodes)
```

**Per-episode logic (binary):**
- Before the episode begins, we know the target's PyBullet object ID (`target_obj_id`).
- Each time the method generates a segmentation mask or selects a pixel/marker, we check
  the PyBullet segmentation buffer to determine which physical object was actually selected.
- If **any** mask/point generated during the episode overlaps with `target_obj_id` →
  **grounding = 1** (success).
- Otherwise → **grounding = 0** (failure).

**Key properties:**
- Grasp success/failure is irrelevant — only perception accuracy matters.
- Intent is irrelevant — even if the method was trying to remove an occluder and
  happened to also segment the target, it counts as a correct grounding.
- "At least once" — the method gets credit if it ever correctly identified the target,
  regardless of how many attempts it took.

---

## Log Format

All methods emit `[GROUNDING]` lines to stdout (captured in the `.log` file) at each
"grounding moment" — the point where the method selects which object to grasp.

### CLARO (`claro/agent.py`)
```
[GROUNDING] obj_id=15, target_obj_id=12, match=False, target_intended=True, name='shoe'
[GROUNDING] obj_id=12, target_obj_id=12, match=True, target_intended=True, name='candle'
```
- **Grounding moment:** After SAM mask from `perceive_find_object` is overlapped with
  PyBullet seg buffer to resolve `actual_obj_id`.
- `target_intended` is informational only (not used for metric).

### OWG (`owg_robot/ui.py`)
```
[GROUNDING] marker=3, obj_id=12, target_obj_id=12, match=True
```
- **Grounding moment:** After VLM picks a SAM marker ID. The corresponding SAM mask is
  checked against the seg buffer (mode of obj_ids under mask).

### ThinkGrasp (`owg_robot/ui.py` + `thinkgrasp/policy.py`)
```
[GROUNDING] obj_id=12, target_obj_id=12, match=True
```
- **Grounding moment:** After LangSAM generates a mask for the target text query. That
  mask is checked against the seg buffer.
- `thinkgrasp/policy.py` returns `langsam_mask` in the action dict for this check.

### GraspMAS (`graspmas/agent.py`)
```
[GROUNDING] pixel=(245,180), obj_id=12, target_obj_id=12, match=True
```
- **Grounding moment:** After multi-agent VLM debate produces a grasp pixel `(x, y)`.
  The seg buffer value at that pixel is the grounded object.

### UnoGrasp (`unograsp/agent.py`)
```
[GROUNDING] pixel=(310,220), obj_id=12, target_obj_id=12, match=True, target_directed=True, predicted_name='ribbed candle'
```
- **Grounding moment:** After VLM predicts a pixel coordinate for the object to grasp.
  The seg buffer at that pixel provides ground truth.
- `target_directed` and `predicted_name` are informational only (not used for metric).

---

## How It Works (Implementation)

Each method follows the same pattern:

1. **Before episode:** Resolve `target_obj_id` from PyBullet:
   ```python
   target_obj_id = env.obj_ids[env.obj_names.index(target_name)]
   ```

2. **At grounding moment:** Check method's selected mask/pixel against seg buffer:
   ```python
   # Mask-based (CLARO, OWG, ThinkGrasp):
   seg_under_mask = seg[mask]
   unique, counts = np.unique(seg_under_mask, return_counts=True)
   grounded_obj_id = int(unique[counts.argmax()])

   # Pixel-based (GraspMAS, UnoGrasp):
   grounded_obj_id = int(seg[y, x])
   ```

3. **Log the result:**
   ```python
   match = (grounded_obj_id == target_obj_id)
   print(f"  [GROUNDING] obj_id={grounded_obj_id}, target_obj_id={target_obj_id}, match={match}")
   ```

---

## Running Experiments (20 episodes, all methods)

Run each method with 20 episodes (seed=100, easy lighting) to generate logs with
`[GROUNDING]` lines:

```bash
# CLARO
python demo_parallel.py --method claro --seed 100 --n_episodes 20 \
    --lighting_mode easy --output_dir rollouts/claro_grounding_20ep

# OWG
python demo_parallel.py --method owg --seed 100 --n_episodes 20 \
    --lighting_mode easy --output_dir rollouts/owg_grounding_20ep

# ThinkGrasp
python demo_parallel.py --method thinkgrasp --seed 100 --n_episodes 20 \
    --lighting_mode easy --output_dir rollouts/thinkgrasp_grounding_20ep

# GraspMAS
python demo_parallel.py --method graspmas --seed 100 --n_episodes 20 \
    --lighting_mode easy --output_dir rollouts/graspmas_grounding_20ep

# UnoGrasp
python demo_parallel.py --method unograsp --seed 100 --n_episodes 20 \
    --lighting_mode easy --output_dir rollouts/unograsp_grounding_20ep
```

Each run produces:
- `rollouts/<method>_grounding_20ep/` — per-episode subdirectories with results
- `rollouts/<method>_grounding_20ep.log` — **main log file with `[GROUNDING]` lines**

---

## Computing Grounding SR from Logs

Use `scripts/compute_grounding_sr.py` to parse the logs and report per-method grounding SR.

### Single method:
```bash
python scripts/compute_grounding_sr.py rollouts/claro_grounding_20ep.log
```

### All methods (comparison table):
```bash
python scripts/compute_grounding_sr.py \
    rollouts/claro_grounding_20ep.log \
    rollouts/owg_grounding_20ep.log \
    rollouts/thinkgrasp_grounding_20ep.log \
    rollouts/graspmas_grounding_20ep.log \
    rollouts/unograsp_grounding_20ep.log
```

### Example output:
```
======================================================================
Method       Episodes   Grounded   No Attempt   Grounding SR
----------------------------------------------------------------------
claro        20         18         0            90.0%
owg          20         16         0            80.0%
thinkgrasp   20         14         1            70.0%
graspmas     20         15         0            75.0%
unograsp     20         17         0            85.0%
======================================================================
```

### Per-episode breakdown:
```bash
python scripts/compute_grounding_sr.py rollouts/claro_grounding_20ep.log --per-episode
```

### JSON output (for programmatic use):
```bash
python scripts/compute_grounding_sr.py rollouts/*_grounding_20ep.log --json > grounding_results.json
```

---

## Edge Cases

| Case | Behavior |
|------|----------|
| `obj_id=0` (background/table) | `match=False` — grounding failure |
| No `[GROUNDING]` lines in episode | Episode counts as grounding failure (method couldn't attempt) |
| Multiple attempts, one correct | Episode = grounded (at-least-once semantics) |
| Method removes occluder and mask happens to overlap target | `match=True` → grounded |
| SAM/LangSAM produces empty mask | No `[GROUNDING]` line emitted (guarded by null checks) |

---

## Column Definitions

| Column | Meaning |
|--------|---------|
| **Episodes** | Total episodes in the log |
| **Grounded** | Episodes where at least one `[GROUNDING]` line had `match=True` |
| **No Attempt** | Episodes with zero `[GROUNDING]` lines (method failed before grounding) |
| **Grounding SR** | `Grounded / Episodes × 100%` |

---

## Notes

- **Deterministic:** Same seed (100) guarantees identical object selection, spawn positions,
  and target assignment across runs. Only log output differs from previous runs.
- **Decoupled from task SR:** An episode can have correct grounding (identified the target)
  but still fail the task (grasp failed mechanically). Conversely, an episode can fail
  grounding on every attempt and succeed if the method accidentally grasps the target.
- **No code changes needed to re-run:** The `[GROUNDING]` logging is already in all method
  files on main. Just re-run with the commands above.
