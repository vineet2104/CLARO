"""
claro/actions.py — Manipulation primitives for CLARO-Agent.

Provides:
- execute_grasp_and_remove: 6-DOF grasp with GraspGen
- execute_push: closed-gripper push in image-relative direction
- GraspGen configuration helpers
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import (
    execute_grasp_and_remove,
    execute_push,
    set_finger_offset,
    set_num_pc_points,
    build_sam_occupancy,
)
