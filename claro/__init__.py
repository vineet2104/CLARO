"""
CLARO-Agent: VLM-driven agentic grasping in cluttered scenes.

This package contains all components specific to the CLARO agent:
- agent.py:      The agentic loop (VLM conversation, tool dispatch)
- perception.py: Scene perception (pointing, SAM segmentation, scene graphs)
- actions.py:    Manipulation primitives (grasp, push)
- models.py:     VLM API clients (Gemini, OpenAI, etc.)
- prompts.py:    Prompt loading and formatting utilities
"""

from claro.agent import ClaroAgent, run_claro_episode
