# CLARO-Agent: Closed-Loop Agentic Reasoning for Open-Vocabulary Grasping

## Overview

CLARO (Closed-Loop Agentic Reasoning for Open-vocabulary grasping) is a VLM-driven agentic system for robotic grasping in cluttered environments. Unlike traditional grasp planning pipelines that follow a fixed detect-plan-execute sequence, CLARO operates as a *closed-loop agent* that iteratively perceives, reasons, and acts — adapting its strategy based on observed outcomes.

The key insight is that grasping in heavy clutter is not a single-shot problem: the target is often occluded, grasps may fail, and the scene changes after each manipulation. CLARO treats this as a multi-step decision-making problem where a VLM serves as both the planner and the adaptive controller.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    CLARO Agent Loop                       │
│                                                          │
│  ┌──────────┐    ┌──────────┐    ┌──────────────────┐  │
│  │ Perceive │───▶│  Reason  │───▶│   Act (Execute)  │  │
│  │  (VLM +  │    │  (VLM)   │    │  (Robot + Sim)   │  │
│  │   SAM)   │◀───│          │◀───│                  │  │
│  └──────────┘    └──────────┘    └──────────────────┘  │
│       ▲                                    │            │
│       └────────────────────────────────────┘            │
│                   Closed Loop                            │
└─────────────────────────────────────────────────────────┘
```

Each iteration:
1. The agent receives the current RGB image
2. The VLM reasons about the scene state and selects a tool
3. The tool is executed (perception or manipulation)
4. The result is fed back as the next observation

The loop continues until the target is in the basket, the budget is exhausted, or the agent determines the task is infeasible.

## Tool Set

CLARO exposes four tools to the VLM, each serving a distinct role:

### 1. `perceive_scene()`

Generates a comprehensive scene graph of all visible objects.

- **Implementation**: VLM-based scene description producing structured output (object names, colors, spatial relations like `on_top_of`, `partially_occluded_by`, `next_to`)
- **Purpose**: Holistic scene understanding, identifying occlusion relationships, planning which objects to clear
- **Cost**: Free (does not consume action budget)

### 2. `perceive_find_object(object_name)`

Precisely locates specific objects using a grounding model pipeline.

- **Implementation**: VLM pointing model (Gemini) predicts pixel coordinates → SAM generates precise segmentation masks → marker IDs assigned
- **Purpose**: Obtain actionable object localization for subsequent manipulation
- **Output**: Marker IDs with associated masks, used as input to grasp/push
- **Cost**: Free

### 3. `grasp_and_remove(object_id)`

Grasps the specified object and places it in the basket.

- **Implementation**: 
  1. Retrieve the SAM mask for the given marker ID
  2. Extract the masked point cloud from RGB-D
  3. Generate 6-DOF grasp candidates using GraspGen (diffusion-based grasp generation)
  4. Filter by approach angle (max 60° from vertical)
  5. Execute up to 2 grasp attempts with the robot
  6. If successful, place the object in the tray
- **Purpose**: Remove objects (either the target to complete the task, or obstructors to clear the path)
- **Cost**: Consumes 1 action from the budget (max 10 per episode)

### 4. `push(object_id, direction, distance_cm)`

Slides an object laterally using a closed-gripper sweep.

- **Implementation**: Descend to object height → sweep horizontally in the specified direction (left/right/up/down) for the given distance (3–20 cm)
- **Purpose**: Clear obstructors laterally without consuming grasp budget
- **Cost**: Free (pushes do not count against the action budget)
- **Directions**: Relative to the camera image (left, right, up, down)

## VLM Integration

### Model

CLARO uses Gemini 3.1 Pro as both planner and perceiver:
- **Planning/reasoning**: Processes the current image + conversation history → selects the next tool call as structured JSON
- **Pointing/grounding**: Locates named objects by predicting pixel coordinates with confidence scores

### Conversation Structure

The VLM maintains a multi-turn conversation where:
- Each turn includes the *current* RGB image as an attachment
- Previous images remain in context, enabling before/after comparison
- Tool results are formatted as structured text (not raw data)
- Warnings are injected when approaching budget limits or idle-perception thresholds

### System Prompt

The system prompt establishes:
- The robot's embodiment and capabilities
- Available tools with precise semantics
- Budget constraints and costs
- Strategic guidance (perceive → plan → clear → grasp)
- Strict JSON output format for tool calls

### Adaptive Strategy

The VLM is instructed to follow a general strategy but adapts based on observations:

1. **Initial perception**: `perceive_scene` to map the full clutter layout
2. **Target assessment**: Determine if the target is directly graspable or occluded
3. **Obstacle removal**: If occluded, identify and clear blocking objects via:
   - `push` for lateral obstructors (free, reliable)
   - `grasp_and_remove` for objects stacked directly on top (more effective but costs budget)
4. **Target grasp**: Once exposed, precisely locate and grasp the target
5. **Recovery**: If a grasp fails, re-perceive (the scene has changed) and adapt

## Grasp Generation

CLARO uses GraspGen, a diffusion-based 6-DOF grasp generation model:

1. **Input**: Masked point cloud of the target object (from SAM segmentation)
2. **Processing**: 4000 points subsampled from the masked region
3. **Generation**: GraspGen produces diverse 6-DOF grasp poses (position + full SO(3) rotation)
4. **Filtering**: Grasps beyond 60° approach angle from vertical are rejected
5. **Execution**: Up to 2 candidates attempted per action, with confidence-based ordering

This contrasts with OWG's 4-DOF GR-ConvNet grasps (top-down only) and ThinkGrasp's GraspNet 6-DOF grasps (geometry-only, no learned ranking).

## Closed-Loop Properties

### Scene Invalidation

After every manipulation action (grasp or push), the agent's perception state is fully invalidated:
- All marker IDs become stale
- The scene graph is marked as outdated
- The agent must re-perceive before acting again

This forces the VLM to observe the *actual* post-manipulation state rather than relying on stale predictions about what the scene should look like.

### Failure Recovery

When a grasp fails:
- The agent receives explicit feedback: "grasp_and_remove failed"
- The current image shows the post-attempt scene (which may have shifted objects)
- The VLM can reason about *why* it failed (wrong object, bad angle, object slipped) and adapt
- Common recovery: re-perceive with a different query, push the object to a better pose, try a different approach

### Budget Awareness

The VLM receives explicit budget information at each step:
- Remaining grasp attempts
- Warnings when budget is low
- Strategic guidance to reserve attempts for the target

## Guard Rails

Several safety mechanisms prevent degenerate behavior:

| Guard | Threshold | Action |
|-------|-----------|--------|
| Idle perception limit | 6 consecutive perception calls without manipulation | Episode terminates |
| Idle perception warning | 4 consecutive perception calls | Warning injected into prompt |
| Budget exhaustion | 0 remaining grasps | VLM told budget is exhausted |
| Budget rejection limit | 3 attempts to act after budget exhaustion | Episode terminates |
| Failed grasp tracking | Accumulated set of failed object names | Warning injected to avoid retrying |

## Key Advantages

### vs. OWG (Open-World Grasp)
- **Closed-loop**: OWG runs a fixed plan (identify → grasp) with no recovery from failures
- **Push strategy**: CLARO can push obstructors for free; OWG can only grasp-and-remove
- **6-DOF grasps**: CLARO uses full 6-DOF GraspGen; OWG uses 4-DOF top-down GR-ConvNet
- **Zero errors**: CLARO never produces unparseable outputs; OWG has VLM parse failures (~7%)

### vs. ThinkGrasp
- **Agentic loop**: CLARO reasons about *strategy* (what to clear, in what order); ThinkGrasp just attempts the target repeatedly
- **Push capability**: CLARO can push; ThinkGrasp can only grasp
- **Adaptive perception**: CLARO chooses what to perceive based on the plan; ThinkGrasp re-segments the same full scene each step
- **Budget efficiency**: CLARO's free pushes preserve grasp budget for the target

### Result

On the benchmark (100 episodes, seed 100, high clutter):

| Method | Easy Lighting | Hard Lighting | High Clutter (Easy) |
|--------|---------------|---------------|---------------------|
| CLARO | 88% | 86% | 95% |
| OWG | 84% | 83% | 79% |
| ThinkGrasp | 74% | 77% | 76% |

CLARO's largest advantage emerges in high-clutter scenes (+16pp over OWG, +19pp over ThinkGrasp on easy lighting) where its agentic push/remove strategy is most impactful.
