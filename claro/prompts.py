"""
claro/prompts.py — Prompt loading and formatting for CLARO-Agent.

Provides:
- System prompt loading
- Per-turn user prompt construction
- Tool result formatting
"""

import os

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "prompts")


def load_system_prompt(filename: str = "system_prompt.txt") -> str:
    """Load the CLARO system prompt from the prompts directory."""
    path = os.path.join(PROMPTS_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def format_tool_result(tool_name: str, success: bool, step: int, **kwargs) -> str:
    """Format a tool result block for the VLM user message."""
    lines = [f"== TOOL RESULT (step {step}) =="]
    outcome = "succeeded" if success else ("failed" if success is False else "—")
    lines.append(f"tool: {tool_name}  |  outcome: {outcome}")

    if tool_name == "perceive_scene":
        scene_graph_block = kwargs.get("scene_graph_block")
        if scene_graph_block:
            lines.append("\nperceive_scene returned the following scene graph:")
            lines.append(scene_graph_block)
        else:
            lines.append(
                "(scene graph parse failed — try again or proceed "
                "with what you can see in the image.)")

    elif tool_name == "perceive_find_object":
        if success and kwargs.get("perception_yaml"):
            lines.append("\nperceive_find_object returned:")
            lines.append(kwargs["perception_yaml"])
            lines.append(
                "Marker IDs above are valid for grasp_and_remove "
                "/ push UNTIL the next manipulation succeeds.")
        else:
            query = kwargs.get("query", "")
            lines.append(
                f"\nperceive_find_object('{query}') → not_found. "
                "The object is either occluded or absent from the "
                "current view; consider clearing obstructors.")

    elif tool_name == "grasp_and_remove":
        obj_name = kwargs.get("object_name", "?")
        if success:
            lines.append(
                f"\ngrasp_and_remove succeeded — '{obj_name}' has been "
                "grasped and placed in the basket. The attached "
                "image shows the resulting scene. Marker IDs are stale.")
        else:
            lines.append(
                f"\ngrasp_and_remove FAILED on '{obj_name}'. "
                "Do NOT retry grasping this same object — "
                "try push, remove a different obstructor, or "
                "try a different approach.")

    elif tool_name == "push":
        obj_name = kwargs.get("object_name", "?")
        direction = kwargs.get("direction", "?")
        dist = kwargs.get("distance_cm", "?")
        if success:
            lines.append(
                f"\npush({obj_name}, {direction}, {dist}cm) succeeded. "
                "Objects may have shifted. Marker IDs are stale.")
        else:
            lines.append(
                f"\npush({obj_name}, {direction}, {dist}cm) FAILED. "
                "Try a different direction or object.")

    elif tool_name == "error":
        lines.append(
            "\n(your previous response could not be parsed as JSON; "
            "please respond with a single valid JSON object.)")

    return "\n".join(lines)


def format_step_info(step: int, remaining_budget: int, max_actions: int,
                     last_tool: str = None) -> str:
    """Format the step info block."""
    return (
        f"== STEP INFO ==\n"
        f"Step {step} | Budget: {remaining_budget} of "
        f"{max_actions} manipulation actions left (perception is free) "
        f"| Last tool: {last_tool or '(none)'}"
    )


def format_budget_warning() -> str:
    """Warning when budget is exhausted."""
    return (
        "⚠️  BUDGET EXHAUSTED — grasp_and_remove and push are "
        "no longer available. You may only call perceive_scene "
        "or perceive_find_object (but these won't help without "
        "manipulation budget). The task has failed."
    )


def format_grasp_failure_warning(failed_objects: set) -> str:
    """Warning about previously failed grasps."""
    obj_list = ", ".join(sorted(failed_objects))
    return (
        f"⚠️  GRASP FAILURES — the following have failed: {obj_list}. "
        f"Do NOT retry them — try push or a different strategy."
    )


def format_perception_loop_warning(count: int, max_count: int) -> str:
    """Warning about excessive perception without action."""
    remaining = max(0, max_count - count)
    return (
        f"⚠️  PERCEPTION WARNING — {count} "
        f"perception calls without action. {remaining} left "
        f"before forced termination. Take a manipulation action!"
    )
