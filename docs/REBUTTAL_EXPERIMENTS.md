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

## 3. Baselines with Gemini 3.1 Pro Planner (Same VLM as CLARO)

**Goal:** Isolate the effect of CLARO's architecture vs. its VLM choice. By giving OWG and ThinkGrasp the same Gemini 3.1 Pro planner that CLARO uses, we show whether CLARO's advantage comes from the planning architecture or from using a stronger VLM.

**Background:**
- Default: OWG and ThinkGrasp use GPT-5.4 as their planner
- This experiment: Replace GPT-5.4 with Gemini 3.1 Pro (`gcp/google/gemini-3.1-pro-preview`)
- CLARO already uses Gemini 3.1 Pro — so this makes the comparison apples-to-apples on the VLM side

**Implementation:** Both methods' VLM call paths now route through `call_model()` (from `models.py`) when given a non-OpenAI model name. This was added to:
- `owg/gpt_utils.py`: `request_gpt()` detects non-OpenAI model prefixes and delegates to `call_model()`
- `thinkgrasp/policy.py`: `ThinkGraspPolicy` routes through `call_model()` for non-OpenAI models

### Experiment 3a: OWG with Gemini 3.1 Pro

```bash
$PYTHON demo_parallel.py --method owg \
    --model_name "gcp/google/gemini-3.1-pro-preview" \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/owg_gemini_seed100_easy_100ep
```

**Baseline:** OWG with GPT-5.4 → 84% easy (Low 87.3%, High 78.9%)

**Fix applied (commit 3801d51):** First run failed 60/74 episodes due to response
parsing incompatibility. OWG's parsers were hardcoded to GPT-5.4's exact output
format. Fixed by:
1. Grounder: Regex-based "final answer is: [IDs]" extraction (case-insensitive, fallback to last bracketed list)
2. Planner: Multiple JSON extraction patterns (Plan: ```json, bare ```json, bare ```, raw JSON array)
3. Grasp ranker: Same regex fix as grounder
4. policy.py: Graceful handling of parse failures (returns action='fail' instead of crash)

Parse failures are now soft failures (episode records reason + continues) not crashes.

### Experiment 3b: ThinkGrasp with Gemini 3.1 Pro

```bash
$PYTHON demo_parallel.py --method thinkgrasp \
    --model_name "gcp/google/gemini-3.1-pro-preview" \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/thinkgrasp_gemini_seed100_easy_100ep
```

**Baseline:** ThinkGrasp with GPT-5.4 → 74% easy (Low 73.4%, High 76.2%)

### Paper framing
- If CLARO still wins: "Even when baselines use the same VLM (Gemini 3.1 Pro), CLARO's architectural features (memory, replanning, pushing) provide X pp additional benefit."
- If baselines improve substantially with Gemini: "VLM quality matters, but CLARO's architecture provides an additional Y pp on top of the VLM upgrade."
- Key comparison: OWG-Gemini vs CLARO-Gemini isolates architecture (both have same VLM, same SAM3).

### Notes
- Gemini routing requires `GOOGLE_API_KEY` in `.env` (for direct Gemini) or `NV_API_KEY` (for `gcp/google/` prefix via NVIDIA gateway)
- The `gcp/google/gemini-3.1-pro-preview` prefix routes through NVIDIA API gateway
- ThinkGrasp's `max_completion_tokens=713` is preserved — Gemini respects this limit

---

## 4. Grounding Backbone Swap: CLARO with Molmo-7B-D Pointer

**Goal:** Show CLARO is robust to the grounding backbone. Replace the default Gemini 3.1 Pro pointer with Molmo-7B-D (a local open-weight pointing model) to demonstrate that CLARO's architectural gains (memory, replanning, pushing) persist even with a weaker grounding module.

**Background:**
- Default: `--pointing_model vlm --pointing_vlm_model gcp/google/gemini-3.1-pro-preview` — Gemini answers "Point to the X" queries
- This experiment: `--pointing_model molmo` — local Molmo-7B-D (`allenai/Molmo-7B-D-0924`) predicts pixel coordinates
- Molmo is a 7B pointing model, NOT an open-world detector — it struggles with complex referring expressions (e.g., "the partially occluded red object behind the yellow cup")
- Already analyzed in `paper/grounding_backbone_swap.tex` but needs empirical validation

**Key differences:**
| | Gemini Pointer | Molmo-7B-D Pointer |
|---|---|---|
| Model size | ~100B+ (API) | 7B (local GPU) |
| Input | Full image + text prompt | Full image + text prompt |
| Output | `{"found": true, "row": ..., "col": ...}` JSON | Raw text with `<point>x, y</point>` coordinates |
| Complex refs | Strong (understands spatial relations, occlusion) | Weak (often fails on multi-hop descriptions) |
| Cost | API cost per call | Free (local inference) |
| Latency | ~1-2s | ~0.5s |

### Experiment 4a: CLARO with Molmo Pointer (Easy Lighting)

```bash
$PYTHON demo_parallel.py --method claro \
    --pointing_model molmo \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/claro_molmo_seed100_easy_100ep
```

### Experiment 4b: CLARO with Molmo Pointer (Hard Lighting)

```bash
$PYTHON demo_parallel.py --method claro \
    --pointing_model molmo \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode hard \
    --save_blend_anim 0 \
    --output_dir rollouts/claro_molmo_seed100_hard_100ep
```

**Baselines:**
- CLARO with Gemini pointer (easy): Low 89.5% / High 88.6% (overall ~89.8%)
- CLARO with Gemini pointer (hard): Low 94.7% / High 84.2% (overall ~92.9%)

**Expected outcome:** ~5-10pp drop due to Molmo's weaker grounding on complex referrals. Estimated: Low ~83% / High ~75%.

### Paper framing
- "CLARO is robust to the grounding backbone and improves with a stronger one"
- Architecture contributes more than any single sub-module: even with Molmo, CLARO + memory still outperforms baselines without memory
- Key comparison: CLARO-Molmo vs No-Memory ablation — if CLARO-Molmo > No-Memory, the architecture (not the pointer) drives the gains

### Notes
- Molmo-7B-D loads on GPU — needs sufficient VRAM alongside SAM3 + GraspGen
- `--n_gpus 2` recommended to fit all models
- Molmo checkpoint auto-downloaded from HuggingFace on first use
- Coordinate parsing: `tools.py:parse_molmo_points()` extracts `<point>x, y</point>` format
- If Molmo fails to find an object, it returns empty points → triggers retry logic in CLARO agent

---

## 5. Oracle-Tools Baseline (No-LLM Fixed-Policy)

**Goal:** Isolate how much CLARO's LLM planning contributes beyond having good tools. The oracle-tools baseline uses CLARO's exact perception and manipulation stack (VLM pointer + SAM3 + GraspGen + push) but replaces the LLM planner with a trivial deterministic loop.

**Strategy (no LLM involvement in planning):**
```
while budget > 0:
    1. perceive_find_object(target_name)  → VLM pointer + SAM3 → mask
    2. Match mask to PyBullet object via seg overlap
    3. execute_grasp_and_remove(matched_object)
    4. If grasp succeeded → check basket → done
    5. If grasp failed → push(random_direction) → goto 1
```

**Key differences from CLARO:**
| | CLARO | Oracle-Tools |
|---|---|---|
| Target selection | LLM decides what to grasp (target OR occluder) | Always grasps target |
| Push direction | LLM reasons about which direction helps | Random choice (left/right/up/down) |
| Strategy adaptation | Re-plans after failure, changes approach | Same fixed loop regardless of outcome |
| Scene understanding | Full scene graph, memory, feedback | None — just "find target, try grasp" |
| Occluder removal | Explicitly identifies and removes blockers | Never grasps non-target objects |

**What this demonstrates:**
- If oracle-tools ≈ CLARO: planning doesn't matter, tools are sufficient
- If CLARO >> oracle-tools: LLM planning is the key differentiator
- Expected gap: ~20-30pp (CLARO ~89% vs oracle-tools ~60-70%)

### Experiment 5a: Oracle-Tools (Easy Lighting)

```bash
$PYTHON demo_parallel.py --method oracle_tools \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/oracle_tools_seed100_easy_100ep
```

### Experiment 5b: Oracle-Tools (Hard Lighting)

```bash
$PYTHON demo_parallel.py --method oracle_tools \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode hard \
    --save_blend_anim 0 \
    --output_dir rollouts/oracle_tools_seed100_hard_100ep
```

**Validated (2 test episodes, seed=7000):**
- Episode 0 (green apple, 0% occlusion): Found → grasped in 1 action → SUCCESS ✓
- Episode 1 (bluetooth speaker, 0% occlusion): Grounding perfect (3/3 correct matches) but grasp fails repeatedly (conf ~0.55-0.73), random pushes can't find clear space → would exhaust budget

### Paper framing
- "Even with oracle access to the target name and CLARO's full tool stack, the absence of LLM-based planning reduces success rate by X pp, confirming that intelligent action sequencing — not just better tools — drives CLARO's performance."
- Particularly strong for high-clutter: oracle-tools can't strategically remove occluders, so gap should widen in high-occlusion episodes.

### Notes
- Uses same `--pointing_model` flag as CLARO (default: `vlm` with Gemini pointer)
- Budget: grasp + push each cost 1 action (same as CLARO with `pushes_count_as_actions: false` — wait, oracle-tools counts pushes as actions for fairness since it has no other strategy)
- 3 consecutive perception failures → abort (prevents infinite loops)
- Push direction is seeded deterministically (reproducible with same seed)

---

## 6. Diverse Instruction Templates (Prompt Robustness)

**Goal:** Verify that methods are robust to natural variation in task phrasing. Instead of always "Grasp the {object}", use 50 different instruction templates drawn from how a user might naturally phrase a retrieval request.

**Background:**
- Default benchmark always uses: `"Grasp the \"{object}\""`
- This experiment: Each episode gets a randomly sampled (but deterministic per seed) instruction template
- Tests whether VLM-based methods (CLARO, OWG, ThinkGrasp) can handle diverse phrasing
- Templates range from simple ("Pick up the {object}") to complex ("The {object} is the target — pick it up and place it in the tray")

**Templates file:** `prompts/diverse_task_templates.txt` (50 templates)

**Implementation:** `--diverse_prompts` flag.
- Template selection is seeded by `episode_seed` → deterministic & reproducible
- The instruction is passed to VLM-based methods as the task query
- CLARO: replaces the `TASK:` line in its system prompt
- OWG: replaces `target_name_prompt` sent to grounder/planner
- ThinkGrasp: replaces `user_query` sent to VLM reasoning
- Oracle-Tools: NOT affected (uses raw target name for find_object, no VLM planning)
- The raw `target_display_name` is always preserved for perception/GT matching

**Example instructions for "red mug":**
```
"Please retrieve the red mug"
"Your task is to grasp the red mug"
"Can you get the red mug for me?"
"The red mug is the target — pick it up and place it in the tray"
"Grab the red mug from among the other objects"
```

### Experiment 6a: CLARO with Diverse Prompts

```bash
$PYTHON demo_parallel.py --method claro \
    --diverse_prompts \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/claro_diverse_seed100_easy_100ep
```

### Experiment 6b: OWG with Diverse Prompts

```bash
$PYTHON demo_parallel.py --method owg \
    --diverse_prompts \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/owg_diverse_seed100_easy_100ep
```

### Experiment 6c: ThinkGrasp with Diverse Prompts

```bash
$PYTHON demo_parallel.py --method thinkgrasp \
    --diverse_prompts \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/thinkgrasp_diverse_seed100_easy_100ep
```

**Baselines (fixed prompts, same seed):**
- CLARO: 89.8% overall
- OWG: 85.7% overall
- ThinkGrasp: 74.0% overall

**Expected outcomes:**
- CLARO: Minimal drop (0-2pp) — Gemini understands diverse instructions well
- OWG: Possible drop (3-5pp) — grounder prompt expects object name, diverse phrasing may confuse it
- ThinkGrasp: Possible drop (2-5pp) — VLM reasoning step may parse differently

### Paper framing
- If robust (≤2pp drop): "All VLM-based methods are robust to natural language instruction variation, confirming that the benchmark's fixed template does not artificially inflate results."
- If OWG/ThinkGrasp drop more than CLARO: "CLARO's architecture handles diverse instructions better because its planning loop can adapt, while fixed-pipeline baselines are more sensitive to prompt format."

### Notes
- Template selection is deterministic per episode_seed — same seed gives same template sequence
- Each task.json records `"diverse_prompts": true` and the actual instruction used
- Oracle-Tools is excluded (no VLM planning, uses raw target name)
- GraspGen-Naive is excluded (no VLM at all)
- The same physical episodes (same objects, same spawns) are used — only the instruction text differs

---

## 7. RoboDexVLM Baseline (VLM Skill-Library Planner)

**Goal:** Add RoboDexVLM (Liu et al., IROS 2025) as a concurrent VLM-agent method comparison. It uses a skill-library prompt (7 primitive skills) with closed-loop replanning + memory.

**Key difference from CLARO:** No push/non-prehensile primitive in the skill library. The only way to declutter is to grasp and remove occluders, which is expensive on budget.

**Validated (1 test episode, seed=7000):**
- Target "green apple" (0% occlusion)
- VLM returned: `##skill01(green apple)##skill02##skill04##skill05##...##`
- First grasp failed → replanned with memory → second grasp succeeded
- Full pipeline working: LangSAM grounding, GraspGen, closed-loop replan

### Experiment 7a: RoboDexVLM (Easy Lighting)

```bash
$PYTHON demo_parallel.py --method robodex_vlm \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode easy \
    --save_blend_anim 0 \
    --output_dir rollouts/robodex_vlm_seed100_easy_100ep
```

### Experiment 7b: RoboDexVLM (Hard Lighting)

```bash
$PYTHON demo_parallel.py --method robodex_vlm \
    --seed 100 --n_episodes 100 \
    --n_workers 4 --n_gpus 2 \
    --lighting_mode hard \
    --save_blend_anim 0 \
    --output_dir rollouts/robodex_vlm_seed100_hard_100ep
```

**Expected outcome:** Similar to ThinkGrasp (~70-75%) on low clutter, but weaker on high clutter due to lack of push primitive. The 10-action budget makes occluder-removal-by-grasping expensive.

### Paper framing
- "RoboDexVLM uses a VLM skill planner but lacks non-prehensile decluttering primitives, limiting its efficiency in high-clutter scenarios where CLARO's push actions provide significant advantage."

---

## Running Notes

| Experiment | Output Dir | Status | Result |
|-----------|-----------|--------|--------|
| 1a: Qwen3 planner | `rollouts/claro_qwen3_planner_seed100_easy_100ep` | Ready to run | — |
| 1b: Qwen3 full | `rollouts/claro_qwen3_full_seed100_easy_100ep` | Ready to run | — |
| 2a: OWG + SAM | `rollouts/owg_sam_seed100_easy_100ep` | Ready to run | — |
| 3a: OWG + Gemini | `rollouts/owg_gemini_seed100_easy_100ep` | Ready to run | — |
| 3b: ThinkGrasp + Gemini | `rollouts/thinkgrasp_gemini_seed100_easy_100ep` | Ready to run | — |
| 4a: CLARO + Molmo (easy) | `rollouts/claro_molmo_seed100_easy_100ep` | Ready to run | — |
| 4b: CLARO + Molmo (hard) | `rollouts/claro_molmo_seed100_hard_100ep` | Ready to run | — |
| 5a: Oracle-Tools (easy) | `rollouts/oracle_tools_seed100_easy_100ep` | Ready to run | — |
| 5b: Oracle-Tools (hard) | `rollouts/oracle_tools_seed100_hard_100ep` | Ready to run | — |
| 6a: CLARO diverse prompts | `rollouts/claro_diverse_seed100_easy_100ep` | Ready to run | — |
| 6b: OWG diverse prompts | `rollouts/owg_diverse_seed100_easy_100ep` | Ready to run | — |
| 6c: ThinkGrasp diverse prompts | `rollouts/thinkgrasp_diverse_seed100_easy_100ep` | Ready to run | — |
| 7a: RoboDexVLM (easy) | `rollouts/robodex_vlm_seed100_easy_100ep` | Ready to run | — |
| 7b: RoboDexVLM (hard) | `rollouts/robodex_vlm_seed100_hard_100ep` | Ready to run | — |
