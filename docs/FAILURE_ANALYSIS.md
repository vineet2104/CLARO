# Failed Episodes Analysis (50ep_low_easy_20260601_071227)

## Overall: 35/50 success (70%), 15 failures

## Failure Categories

### 1. FLAT/THIN OBJECTS — GraspGen can't generate high-confidence grasps (6 episodes)
**Eps: 3, 5, 19, 28, 42, 44** (all computer mice + 1 wireless mouse)

Root cause: Computer mice are flat, thin objects that produce very few valid
6-DOF grasps. GraspGen either:
- Generates grasps below confidence threshold (< 0.8)
- Produces 0 grasps that survive the angle/distance filter
- Makes contact but can't lift the flat profile

Pattern: Agent correctly identifies and locates the target, pushes to isolate
it, but repeated grasp attempts all fail mechanically. The VLM reasoning is
sound — the manipulation execution is the bottleneck.

### 2. SMALL/DIFFICULT GEOMETRY — Gripper can't establish contact (4 episodes)
**Eps: 9, 32 (canned peaches), 10 (toy train), 35 (squeeze tube)**

Root cause: Objects either too small for the gripper aperture, or cylindrical
objects that roll away on contact. GraspGen finds grasps with good confidence
but execution results in "no contact."

### 3. OBJECT KNOCKED OFF TABLE (1 episode)
**Ep 45 (mustard bottle)**

Root cause: During a grasp attempt, the mustard bottle was accidentally knocked
off the table. The agent correctly recognized it was gone but couldn't recover.

### 4. PERCEPTION LOOP — VLM couldn't identify target (1 episode)
**Ep 31 (soda can)**

Root cause: 6 consecutive perception calls without any manipulation. The VLM
kept re-perceiving but never committed to an action. Likely confused about
which object is the "soda can."

### 5. HEAVY OCCLUSION + GRASP FAILURE (2 episodes)
**Eps: 20, 21 (blue rubber duck)**

Root cause: Target was 100% occluded (ep 20) or required multiple pushes
to expose. After exposure, grasp attempts failed (low confidence or
"no contact"). Combined perception + manipulation difficulty.

### 6. LOW CONFIDENCE AT WORKSPACE EDGE (1 episode)
**Ep 43 (plastic tumbler)**

Root cause: Object pushed to workspace edge where GraspGen can't produce
high-confidence grasps (all below 0.8 threshold). Agent correctly diagnosed
the issue but couldn't recover within budget.

## Key Insights

1. **Computer mouse is the hardest object** (5/15 failures = 33% of all failures).
   Flat profile defeats the gripper geometry.

2. **GraspGen confidence filtering (0.8) is protective but costly** — prevents
   bad grasps but causes budget exhaustion on difficult objects.

3. **VLM reasoning is generally sound** — failures are almost always at the
   manipulation/execution level, not the planning level.

4. **Push strategy works well** — 95%+ push success rate across all episodes.
   The issue is that pushes alone can't solve geometry-incompatible grasps.
