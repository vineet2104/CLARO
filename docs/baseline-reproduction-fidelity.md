# Baseline Reproduction Fidelity — Supplementary Material

## Summary Table

| Baseline | VLM | Grounding | Grasping | Integration | Fidelity |
|----------|-----|-----------|----------|-------------|----------|
| **CLARO** | Gemini 3.1 Pro | SAM3 (point) | GraspGen 6-DOF | Native (ours) | — |
| **OWG** | GPT-4o | SAM3 (box) | GR-ConvNet 4-DOF | Re-implemented | Re-paired |
| **ThinkGrasp** | GPT-4o | LangSAM | GraspNet 6-DOF | Re-implemented | Re-paired |
| **GraspMAS** | GPT-4o (3-agent) | VLPart+SAM | RAGT 6-DOF | Re-implemented | Reproduced |
| **UnoGrasp** | Qwen2.5-VL (fine-tuned) | SAM3 (point) | GraspNet 6-DOF | Re-implemented | Re-paired |
| **UnoGrasp-GSAM** | Qwen2.5-VL (fine-tuned) | GroundedSAM (text) | GraspNet 6-DOF | Re-implemented | Reproduced |
| **GraspGen-Naive** | None | SAM3 (random) | GraspGen 6-DOF | Novel baseline | — |

## Fidelity Levels

- **Native**: Our method; ground truth implementation
- **Reproduced**: Uses author-released code/weights with minimal adaptation to our env
- **Re-paired**: Uses author-released perception model but different grounding/grasping
  pipeline adapted to our simulation environment

## Per-Baseline Details

### OWG (Open-World Grasping)
- **Paper pipeline**: VLM → open-vocab detector → GR-ConvNet 4-DOF grasps
- **Our pipeline**: VLM (GPT-4o) → SAM3 → GR-ConvNet 4-DOF grasps
- **Difference**: SAM3 replaces open-vocab detector; same grasp generator
- **Justification**: SAM3 provides stronger grounding; 4-DOF grasps preserved

### ThinkGrasp
- **Paper pipeline**: VLM reasoning → LangSAM → GraspNet 6-DOF
- **Our pipeline**: VLM (GPT-4o) → LangSAM (via Ray actor) → GraspNet 6-DOF
- **Difference**: Minimal — same models, adapted for PyBullet UR5 workspace
- **Justification**: Faithful reproduction of perception + grasp pipeline

### GraspMAS (Multi-Agent System)
- **Paper pipeline**: VLPart detection → 3-agent VLM (observer/planner/coder) → RAGT grasps
- **Our pipeline**: Same (VLPart + multi-agent GPT-4o + RAGT)
- **Difference**: Adapted prompts for our scene format; same RAGT weights
- **Justification**: Full pipeline preserved including multi-agent architecture

### UnoGrasp (Point-Prompted)
- **Paper pipeline**: Fine-tuned Qwen2.5-VL → GroundedSAM (text) → GraspNet (full scene)
- **Our pipeline**: Fine-tuned Qwen2.5-VL → SAM3 (point-prompted) → GraspNet (masked PC)
- **Difference**: SAM3 point-prompting vs GroundedSAM text-prompting; masked vs full PC
- **Justification**: More direct use of VLM's coordinate output; avoids text→detection step

### UnoGrasp-GSAM (Author Pipeline)
- **Paper pipeline**: VLM → GroundedSAM → GraspNet
- **Our pipeline**: Same (VLM → GroundedSAM → GraspNet), adapted for PyBullet
- **Difference**: Minimal — execution environment only
- **Justification**: Provides fair comparison to our re-paired UnoGrasp variant

### GraspGen-Naive (Lower Bound)
- **Design**: No VLM reasoning; random object selection → GraspGen on each → best confidence
- **Purpose**: Lower-bound baseline showing value of intelligent object selection
- **Expected SR**: ~0% for target retrieval (random chance of grasping correct object)

## Fair Evaluation Protocol

All baselines evaluated under identical conditions:
- Same PyBullet environment (UR5 + Robotiq 2F-140)
- Same object set (unified_objects, 25GB)
- Same seed (100) → identical episode sequences
- Same budget: 10 manipulation actions per episode
- Same camera: 720×720 RGB-D, fixed overhead view
- Same success criterion: target object in basket
- Post-hoc clutter categorization (occlusion threshold = 55%)
- Blender video rendering for qualitative comparison

## UnoBench Checkpoint Validation

Partial validation (1,107/8,350 queries) shows SR-F1 = 12.1% vs paper's ~60%+.
The gap is attributed to coordinate localization precision on 1200×1200 images.
In our sim pipeline, this is mitigated by SAM3 point-prompting (tolerant to small
coordinate errors) — the VLM's semantic understanding transfers effectively even
if exact pixel coordinates are imprecise.
