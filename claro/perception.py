"""
claro/perception.py — Scene perception for CLARO-Agent.

Provides:
- Model loading (Molmo, RoboRefer, SAM3)
- Pointing backends (VLM, Molmo, RoboRefer)
- Scene perception (perceive_scene_v2, perceive_find_object)
- Perception formatting (build_perception_meta, format_perception_yaml, etc.)
- SAM occupancy mask construction
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import (
    # Model loading
    load_molmo_model,
    load_sam3_model,
    SAM3_WEIGHTS,
    load_roborefer_model,
    set_pointing_backend,

    # Perception functions
    perceive_scene,
    perceive_scene_v2,
    perceive_find_object,

    # Scene graph
    format_scene_graph_block,
    draw_scene_graph_overlay,

    # Perception formatting
    build_perception_meta,
    format_perception_yaml,
    format_marker_mapping,

    # Debug visualization
    draw_pointing_debug,

    # SAM occupancy
    build_sam_occupancy,
)
