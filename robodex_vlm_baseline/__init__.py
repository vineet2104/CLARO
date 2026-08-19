"""RoboDexVLM baseline (Liu et al., IROS 2025).

Faithful reproduction of the paper's closed-loop VLM skill-library planner
with replan + memory, using LangSAM for grounding and GraspGen for 6-DoF
grasp generation (replacing closed-source AnyGrasp).
"""

from robodex_vlm_baseline.policy import RoboDexVLMPolicy, run_robodex_vlm_episode

__all__ = ["RoboDexVLMPolicy", "run_robodex_vlm_episode"]
