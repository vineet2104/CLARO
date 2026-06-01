"""
robot_humanoid.py — Unitree G1 Humanoid Robot Setup
====================================================

Mirrors robot.py (UR5 + Robotiq) but for the Unitree G1 humanoid
with Inspire dexterous hands.

The G1 has:
  - 6 DOF legs (3 hip + knee + 2 ankle) × 2
  - 3 DOF waist (yaw, roll, pitch)
  - 7 DOF arms (3 shoulder + elbow + 3 wrist) × 2
  - 7 DOF hands (3 thumb + 2 middle + 2 index) × 2

For tabletop manipulation we fix the base (standing), lock legs/waist,
and control ONE arm at a time with the 3-finger hand doing a
parallel pinch grasp (index + thumb).
"""

from collections import namedtuple
from attrdict import AttrDict
import functools
import pybullet as p
import numpy as np


# ── Joint name lists ──

LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

LEFT_HAND_JOINTS = [
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
]

RIGHT_HAND_JOINTS = [
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
]

# Default arm rest pose — arms lowered, elbows slightly bent, hands at sides
LEFT_ARM_REST = [-0.3, 0.2, 0.0, 0.6, 0.0, -0.2, 0.0]
RIGHT_ARM_REST = [-0.3, -0.2, 0.0, 0.6, 0.0, -0.2, 0.0]

# Hand open pose (all fingers extended)
HAND_OPEN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

# Hand closed / pinch pose (thumb + index close for parallel pinch)
LEFT_HAND_PINCH = [0.8, -0.4, 1.2, -1.2, -1.2, -1.2, -1.2]
RIGHT_HAND_PINCH = [0.8, -0.4, -1.2, 1.2, 1.2, 1.2, 1.2]


def setup_g1_humanoid(p_client, robot_id):
    """
    Parse the G1 URDF joints and return control structures.

    Returns:
        joints:           AttrDict of all jointInfo entries
        left_arm_ids:     list of joint IDs for left arm (7 DOF)
        right_arm_ids:    list of joint IDs for right arm (7 DOF)
        left_hand_ids:    list of joint IDs for left hand fingers
        right_hand_ids:   list of joint IDs for right hand fingers
        all_joint_ids:    list of all movable joint IDs
    """
    jointTypeList = ["REVOLUTE", "PRISMATIC", "SPHERICAL", "PLANAR", "FIXED"]
    numJoints = p_client.getNumJoints(robot_id)

    jointInfo = namedtuple("jointInfo",
                           ["id", "name", "type", "lowerLimit", "upperLimit",
                            "maxForce", "maxVelocity", "controllable"])
    joints = AttrDict()

    for i in range(numJoints):
        info = p_client.getJointInfo(robot_id, i)
        jid = info[0]
        jname = info[1].decode("utf-8")
        jtype = jointTypeList[info[2]]
        ll = info[8]
        ul = info[9]
        maxF = info[10]
        maxV = info[11]
        controllable = (jtype != "FIXED")

        ji = jointInfo(jid, jname, jtype, ll, ul, maxF, maxV, controllable)
        joints[jname] = ji

        # Set all revolute joints to zero velocity (static) initially
        if jtype == "REVOLUTE":
            p_client.setJointMotorControl2(
                robot_id, jid, p.VELOCITY_CONTROL,
                targetVelocity=0, force=0)

    # Resolve joint IDs by name
    def _ids(names):
        return [joints[n].id for n in names if n in joints]

    left_arm_ids = _ids(LEFT_ARM_JOINTS)
    right_arm_ids = _ids(RIGHT_ARM_JOINTS)
    left_hand_ids = _ids(LEFT_HAND_JOINTS)
    right_hand_ids = _ids(RIGHT_HAND_JOINTS)

    # All movable joints
    all_joint_ids = [j.id for j in joints.values() if j.type != "FIXED"]

    return joints, left_arm_ids, right_arm_ids, left_hand_ids, right_hand_ids, all_joint_ids


def get_eef_link_id(joints, side="right"):
    """Get the end-effector link ID (wrist yaw joint) for the given arm side."""
    name = f"{side}_wrist_yaw_joint"
    return joints[name].id


def get_finger_pad_ids(joints, side="right"):
    """Get the finger tip joint IDs for grasp contact checking.
    
    Uses thumb + middle finger (closer together than thumb + index
    on the Inspire hand).
    """
    return [
        joints[f"{side}_hand_middle_1_joint"].id,
        joints[f"{side}_hand_thumb_2_joint"].id,
    ]
