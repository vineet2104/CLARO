"""
env_humanoid.py — PyBullet Environment with Unitree G1 Humanoid
================================================================

Drop-in replacement for env.py's Environment class. The G1 humanoid
stands behind the table and manipulates objects with its right arm
(7-DOF) and Inspire dexterous hand (pinch grasp via index + thumb).

The public API matches Environment exactly so that RobotEnvUI,
GR-ConvNet grasps, and the VLM demo loop work without changes:
  - load_obj / load_isolated_obj
  - set_obj_grasps / get_obj_grasps
  - grasp(pos, roll, opening, height)
  - pick_obj_by_id / put_obj_in_tray / put_obj_in_free_space
  - move_ee(action)
  - reset_robot()
  - get_obs()
"""

import os
import math
import time
import numpy as np
import pybullet as p
import pybullet_data
import random
import cv2
from PIL import Image
from typing import *

from .camera import Camera
from .robot_humanoid import (
    setup_g1_humanoid,
    get_eef_link_id,
    get_finger_pad_ids,
    LEFT_ARM_JOINTS,
    RIGHT_ARM_JOINTS,
    LEFT_HAND_JOINTS,
    RIGHT_HAND_JOINTS,
    LEFT_ARM_REST,
    RIGHT_ARM_REST,
    HAND_OPEN,
    LEFT_HAND_PINCH,
    RIGHT_HAND_PINCH,
)

# Reuse constants from the original env
from .env import (
    CAM_X, CAM_Y, CAM_Z,
    TARGET_LOCATIONS,
    TARGET_ZONE_POS,
    FailToReachTargetError,
)


class HumanoidEnvironment:
    """
    PyBullet environment with Unitree G1 humanoid replacing the UR5.

    The G1 stands behind the table with its base fixed. Only the right arm
    is used for manipulation (left arm stays at rest). The Inspire hand
    performs a parallel pinch grasp (index finger + thumb).

    All public methods match the original Environment API.
    """

    # ── Constants (matched to original Environment) ──
    OBJECT_INIT_HEIGHT = 1.05
    GRIPPER_MOVING_HEIGHT = 1.10
    GRIPPER_GRASPED_LIFT_HEIGHT = 1.15
    TARGET_ZONE_POS = [0.25, -0.35, 0.785]  # Override for humanoid reach
    SIMULATION_STEP_DELAY = 0.0005
    FINGER_LENGTH = 0.0           # Not used directly; z_offset handles the full wrist-to-pinch offset
    Z_TABLE_TOP = 0.785
    GRIP_REDUCTION = 0.70
    DIST_BACKGROUND = 1.115
    IMG_SIZE = 224
    PIX_CONVERSION = 277
    IMG_ROTATION = -np.pi * 0.54
    CAM_ROTATION = 0
    DEPTH_RADIUS = 1
    TARGET_LOCATIONS = TARGET_LOCATIONS

    # G1 specific
    G1_URDF = "urdf/g1_humanoid/g1_29dof_with_hand_rev_1_0.urdf"
    G1_BASE_POS = [0.05, -0.85, 0.773]     # Standing behind table (close enough to reach)
    G1_BASE_ORN = [0, 0, np.pi / 2]        # Facing +Y (towards table)
    ACTIVE_SIDE = "right"                    # Which arm to use

    def __init__(self,
                 camera: Camera,
                 asset_root="./owg_robot/assets",
                 vis=False,
                 debug=False,
                 finger_length=0.04,
                 n_grasp_attempts=3) -> None:
        self.vis = vis
        self.debug = debug
        self.camera = camera
        self.IMG_SIZE = camera.width
        self.N_GRASP_ATTEMPTS = n_grasp_attempts
        self.FINGER_LENGTH = finger_length
        self.assets_root = asset_root

        # Same transform matrices as original
        img_center = self.IMG_SIZE / 2 - 0.5
        self.img_to_cam = self._get_transform_matrix(
            -img_center / self.PIX_CONVERSION,
            img_center / self.PIX_CONVERSION, 0, self.IMG_ROTATION)
        self.cam_to_robot_base = self._get_transform_matrix(
            camera.x, camera.y, camera.z, self.CAM_ROTATION)

        self.obj_init_pos = (camera.x, camera.y)
        self.obj_ids = []
        self.obj_names = []
        self.obj_positions = []
        self.obj_orientations = []
        self.obj_grasps = []
        self.obj_grasp_rects = []

        # ── Create PyBullet world ──
        self.physicsClient = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -10)

        self.planeID = p.loadURDF("plane.urdf")
        self.tableID = p.loadURDF(
            os.path.join(self.assets_root, "urdf/objects/table.urdf"),
            [0.0, -0.65, 0.76],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True)
        # Target table and tray — positioned within humanoid arm reach
        # (Original UR5 tray was at [0.7, 0.0, 0.66] which is unreachable)
        self.HUMANOID_TRAY_POS = [0.25, -0.35, 0.785]
        self.target_table_id = p.loadURDF(
            os.path.join(self.assets_root, "urdf/objects/target_table.urdf"),
            [0.25, -0.35, 0.66],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True)
        self.target_id = p.loadURDF(
            os.path.join(self.assets_root, "urdf/objects/traybox.urdf"),
            self.HUMANOID_TRAY_POS,
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,
            globalScaling=0.6)

        # ── Load G1 humanoid ──
        self.robot_id = p.loadURDF(
            os.path.join(self.assets_root, self.G1_URDF),
            self.G1_BASE_POS,
            p.getQuaternionFromEuler(self.G1_BASE_ORN),
            useFixedBase=True,
            flags=p.URDF_USE_INERTIA_FROM_FILE)

        (self.joints,
         self.left_arm_ids,
         self.right_arm_ids,
         self.left_hand_ids,
         self.right_hand_ids,
         self.all_joint_ids) = setup_g1_humanoid(p, self.robot_id)

        # Active arm configuration
        if self.ACTIVE_SIDE == "right":
            self.arm_joint_ids = self.right_arm_ids
            self.hand_joint_ids = self.right_hand_ids
            self.arm_rest_pose = RIGHT_ARM_REST
            self.hand_pinch = RIGHT_HAND_PINCH
            self.inactive_arm_ids = self.left_arm_ids
            self.inactive_hand_ids = self.left_hand_ids
            self.inactive_arm_rest = LEFT_ARM_REST
        else:
            self.arm_joint_ids = self.left_arm_ids
            self.hand_joint_ids = self.left_hand_ids
            self.arm_rest_pose = LEFT_ARM_REST
            self.hand_pinch = LEFT_HAND_PINCH
            self.inactive_arm_ids = self.right_arm_ids
            self.inactive_hand_ids = self.right_hand_ids
            self.inactive_arm_rest = RIGHT_ARM_REST

        self.eef_id = get_eef_link_id(self.joints, self.ACTIVE_SIDE)
        self.finger_pad_ids = get_finger_pad_ids(self.joints, self.ACTIVE_SIDE)

        # Set friction on finger pads
        for fid in self.finger_pad_ids:
            p.changeDynamics(self.robot_id, fid, lateralFriction=1.0)

        # Waist joints (yaw, roll, pitch) — needed for reach
        self.waist_joint_ids = []
        for name in ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]:
            if name in self.joints:
                self.waist_joint_ids.append(self.joints[name].id)

        # Leg joints — everything that's not arm, hand, or waist
        leg_joints = []
        non_leg = set(self.left_arm_ids + self.right_arm_ids +
                      self.left_hand_ids + self.right_hand_ids +
                      self.waist_joint_ids)
        for j in self.joints.values():
            if j.type != "FIXED" and j.id not in non_leg:
                leg_joints.append(j.id)
        self.leg_joint_ids = leg_joints

        # Control set: active arm + waist (IK solves for these)
        self.control_joint_ids = set(self.arm_joint_ids + self.waist_joint_ids)

        # IK constraint arrays (lock everything except active arm + waist)
        self._build_ik_constraints()

        # Gripper limits (for API compat with Environment)
        self.gripper_open_limit = (0.0, 0.085)
        self.ee_position_limit = ((-0.8, 0.8), (-1.2, 0.2), (0.785, 1.4))

        # Constraint-based grasp tracking
        self._grasp_constraint = None
        self._grasped_obj_id = None

        self.reset_robot()

    def _build_ik_constraints(self):
        """Pre-compute IK constraint arrays for the active arm + waist."""
        nj = p.getNumJoints(self.robot_id)
        self._ik_lower = []
        self._ik_upper = []
        self._ik_ranges = []
        self._ik_rest = []

        # Map from movable joint index to joint ID
        self._movable_to_id = []

        for i in range(nj):
            info = p.getJointInfo(self.robot_id, i)
            if info[2] == 4:  # FIXED
                continue
            self._movable_to_id.append(i)
            ll, ul = info[8], info[9]
            if i in self.control_joint_ids:
                self._ik_lower.append(ll)
                self._ik_upper.append(ul)
                self._ik_ranges.append(max(ul - ll, 0.001))
                self._ik_rest.append(0.0)
            else:
                # Lock to zero (standing pose)
                self._ik_lower.append(-0.001)
                self._ik_upper.append(0.001)
                self._ik_ranges.append(0.002)
                self._ik_rest.append(0.0)

    @staticmethod
    def _get_transform_matrix(x, y, z, rot):
        return np.array([[np.cos(rot), -np.sin(rot), 0, x],
                         [np.sin(rot), np.cos(rot), 0, y],
                         [0, 0, 1, z],
                         [0, 0, 0, 1]])

    # Alias for compatibility
    get_transform_matrix = _get_transform_matrix

    # ──────────────────────────────────────────────────────────────────
    # Simulation
    # ──────────────────────────────────────────────────────────────────

    # Capture a video frame every N simulation steps (not wall-clock throttled)
    FRAME_EVERY_N_STEPS = 5

    def step_simulation(self):
        p.stepSimulation()
        if self.vis:
            self._sim_step_count = getattr(self, '_sim_step_count', 0) + 1
            if self._sim_step_count % self.FRAME_EVERY_N_STEPS == 0:
                self._force_capture_frame()

    def _force_capture_frame(self):
        """Capture a dual-view frame unconditionally (bypass time throttle)."""
        if not getattr(self.camera, '_rec_video_path', None):
            return

        import pybullet as _p
        # 3rd-person view (left panel)
        _, _, color_3rd, _, _ = _p.getCameraImage(
            self.camera.width, self.camera.height,
            self.camera.vis_view_matrix, self.camera.vis_projection_matrix)
        rgb_3rd = np.ascontiguousarray(
            np.array(color_3rd, dtype=np.uint8).reshape(
                self.camera.height, self.camera.width, 4)[:, :, :3])

        # Top-down perception view (right panel)
        _, _, color_top, _, _ = _p.getCameraImage(
            self.camera.width, self.camera.height,
            self.camera.view_matrix, self.camera.projection_matrix)
        rgb_top = np.ascontiguousarray(
            np.array(color_top, dtype=np.uint8).reshape(
                self.camera.height, self.camera.width, 4)[:, :, :3])

        # Labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(rgb_3rd, "3rd Person", (8, 24),
                     font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(rgb_top, "Top-Down (Perception)", (8, 24),
                     font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        frame = np.concatenate([rgb_3rd, rgb_top], axis=1)

        if self.camera._rec_writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.camera._rec_writer = cv2.VideoWriter(
                self.camera._rec_video_path, fourcc,
                self.camera.VIDEO_CAPTURE_FPS, (w, h))
        self.camera._rec_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    @staticmethod
    def is_still(handle):
        still_eps = 1e-3
        lin_vel, ang_vel = p.getBaseVelocity(handle)
        return np.abs(lin_vel).sum() + np.abs(ang_vel).sum() < still_eps

    def wait_until_still(self, objID, max_wait_epochs=100):
        for _ in range(max_wait_epochs):
            self.step_simulation()
            if self.is_still(objID):
                return

    def wait_until_all_still(self, max_wait_epochs=1000):
        for _ in range(max_wait_epochs):
            self.step_simulation()
            if all(self.is_still(oid) for oid in self.obj_ids):
                return

    def dummy_simulation_steps(self, n):
        for _ in range(n):
            p.stepSimulation()

    # ──────────────────────────────────────────────────────────────────
    # Robot control
    # ──────────────────────────────────────────────────────────────────

    def reset_robot(self):
        """Reset humanoid to standing rest pose with arms at sides."""
        # Lock legs to zero (standing straight)
        for jid in self.leg_joint_ids:
            p.resetJointState(self.robot_id, jid, 0.0)
            p.setJointMotorControl2(
                self.robot_id, jid, p.POSITION_CONTROL,
                targetPosition=0.0, force=500, maxVelocity=1.0)

        # Reset waist to zero (upright)
        for jid in self.waist_joint_ids:
            p.resetJointState(self.robot_id, jid, 0.0)
            p.setJointMotorControl2(
                self.robot_id, jid, p.POSITION_CONTROL,
                targetPosition=0.0, force=300, maxVelocity=2.0)

        # Active arm to rest
        for jid, pos in zip(self.arm_joint_ids, self.arm_rest_pose):
            p.resetJointState(self.robot_id, jid, pos)
            p.setJointMotorControl2(
                self.robot_id, jid, p.POSITION_CONTROL,
                targetPosition=pos, force=200, maxVelocity=2.0)

        # Inactive arm to rest
        for jid, pos in zip(self.inactive_arm_ids, self.inactive_arm_rest):
            p.resetJointState(self.robot_id, jid, pos)
            p.setJointMotorControl2(
                self.robot_id, jid, p.POSITION_CONTROL,
                targetPosition=pos, force=200, maxVelocity=2.0)

        # Open both hands
        for jid in self.hand_joint_ids + self.inactive_hand_ids:
            p.resetJointState(self.robot_id, jid, 0.0)
            p.setJointMotorControl2(
                self.robot_id, jid, p.POSITION_CONTROL,
                targetPosition=0.0, force=50, maxVelocity=3.0)

        for _ in range(60):
            self.step_simulation()

    def move_arm_away(self):
        """Move active arm to rest pose (out of camera view)."""
        for jid, pos in zip(self.arm_joint_ids, self.arm_rest_pose):
            p.setJointMotorControl2(
                self.robot_id, jid, p.POSITION_CONTROL,
                targetPosition=pos, force=200, maxVelocity=2.0)
        for _ in range(200):
            self.step_simulation()

    def get_ee_pos(self):
        ee = p.getLinkState(self.robot_id, self.eef_id)
        return np.float32(ee[0]), np.float32(ee[1])

    def _solve_ik(self, target_pos, orn=None, n_iters=5):
        """Solve IK and return dict of {joint_id: target_angle} for control joints."""
        rest = list(self._ik_rest)
        best_solution = None
        best_err = float('inf')

        # Save ALL joint states (including hand, legs, etc.)
        saved_all = {}
        for jid in self._movable_to_id:
            saved_all[jid] = p.getJointState(self.robot_id, jid)[0]

        # Reset ALL non-control joints to their locked position (0.0)
        # This is critical — IK assumes the full kinematic chain,
        # so if hand/leg joints are at non-zero the FK is wrong.
        for idx, jid in enumerate(self._movable_to_id):
            if jid not in self.control_joint_ids:
                p.resetJointState(self.robot_id, jid, 0.0)

        for _ in range(n_iters):
            ik_kwargs = dict(
                bodyUniqueId=self.robot_id,
                endEffectorLinkIndex=self.eef_id,
                targetPosition=target_pos,
                lowerLimits=self._ik_lower,
                upperLimits=self._ik_upper,
                jointRanges=self._ik_ranges,
                restPoses=rest,
                maxNumIterations=200,
            )
            if orn is not None:
                ik_kwargs["targetOrientation"] = orn

            ik_solution = p.calculateInverseKinematics(**ik_kwargs)

            # Apply control joints to check error
            for idx, jid in enumerate(self._movable_to_id):
                if jid in self.control_joint_ids:
                    p.resetJointState(self.robot_id, jid, ik_solution[idx])

            actual = np.array(p.getLinkState(self.robot_id, self.eef_id)[0])
            err = np.linalg.norm(actual - np.array(target_pos))

            if err < best_err:
                best_err = err
                best_solution = {
                    self._movable_to_id[idx]: ik_solution[idx]
                    for idx in range(len(self._movable_to_id))
                    if self._movable_to_id[idx] in self.control_joint_ids
                }

            # Update rest poses for next iteration
            for idx, jid in enumerate(self._movable_to_id):
                if jid in self.control_joint_ids:
                    rest[idx] = ik_solution[idx]

            if best_err < 0.03:
                break

        # Restore ALL joints to their original state
        for jid, val in saved_all.items():
            p.resetJointState(self.robot_id, jid, val)

        return best_solution, best_err

    def move_ee(self, action, max_step=300, check_collision_config=None,
                custom_velocity=None, try_close_gripper=False, verbose=False):
        """
        Move end-effector to target position using IK.

        Uses interpolated joint teleportation (resetJointState) for reliable
        convergence, with physics steps for natural-looking motion in videos.

        Args:
            action: (x, y, z, orn_quaternion_or_None)
        """
        x, y, z, orn = action
        x = np.clip(x, *self.ee_position_limit[0])
        y = np.clip(y, *self.ee_position_limit[1])
        z = np.clip(z, *self.ee_position_limit[2])

        target_pos = [x, y, z]

        # Solve IK
        solution, ik_err = self._solve_ik(target_pos, orn)
        if verbose:
            print(f"IK error: {ik_err:.4f}m")

        if solution is None:
            return False, p.getLinkState(self.robot_id, self.eef_id)[0:2]

        # Get current joint positions
        current = {jid: p.getJointState(self.robot_id, jid)[0]
                   for jid in solution}

        # Ensure non-control joints (legs, inactive arm) stay at zero
        # so the kinematic chain is consistent with IK solution
        for idx, jid in enumerate(self._movable_to_id):
            if jid not in self.control_joint_ids and jid not in set(self.hand_joint_ids):
                p.resetJointState(self.robot_id, jid, 0.0)
                p.setJointMotorControl2(
                    self.robot_id, jid, p.POSITION_CONTROL,
                    targetPosition=0.0, force=500, maxVelocity=1.0)

        # Interpolate over n_interp steps for smooth motion + video frames
        n_interp = min(max_step, 120)
        for step in range(n_interp):
            t = (step + 1) / n_interp
            for jid, target_val in solution.items():
                interp_val = current[jid] * (1 - t) + target_val * t
                p.resetJointState(self.robot_id, jid, interp_val)
                # Also set motor target so physics doesn't fight
                p.setJointMotorControl2(
                    self.robot_id, jid, p.POSITION_CONTROL,
                    targetPosition=interp_val, force=300, maxVelocity=3.0)

            self.step_simulation()

            if try_close_gripper and self.gripper_contact():
                self.close_gripper(check_contact=True)

        real_xyz, real_orn = p.getLinkState(self.robot_id, self.eef_id)[0:2]
        final_err = np.linalg.norm(np.array([x, y, z]) - np.array(real_xyz))
        success = final_err < 0.05  # 5cm tolerance

        if verbose:
            print(f"Final pos: {real_xyz}, err: {final_err:.4f}m")

        return success, (real_xyz, real_orn)

    # ──────────────────────────────────────────────────────────────────
    # Gripper (hand) control
    # ──────────────────────────────────────────────────────────────────

    def move_gripper(self, gripper_opening_length: float, step: int = 120):
        """Open/close the hand. 0 = closed, 0.085 = fully open."""
        # Release constraint if opening
        if gripper_opening_length > 0.04:
            self._release_grasp_constraint()

        # Map opening length [0, 0.085] to hand joint interpolation
        t = np.clip(gripper_opening_length / 0.085, 0, 1)  # 1=open, 0=closed
        pinch = np.array(self.hand_pinch)
        open_pose = np.zeros_like(pinch)
        target = open_pose * t + pinch * (1 - t)

        for _ in range(step):
            for jid, pos in zip(self.hand_joint_ids, target):
                p.setJointMotorControl2(
                    self.robot_id, jid, p.POSITION_CONTROL,
                    targetPosition=pos, force=50, maxVelocity=3.0)
            self.step_simulation()

    def auto_close_gripper(self, step: int = 120, check_contact: bool = False):
        """Gradually close hand; create constraint when contact detected."""
        pinch = self.hand_pinch
        for s in range(1, step):
            t = float(s) / step  # goes from 0 (open) to 1 (closed)
            target = [p_val * t for p_val in pinch]
            for jid, pos in zip(self.hand_joint_ids, target):
                p.setJointMotorControl2(
                    self.robot_id, jid, p.POSITION_CONTROL,
                    targetPosition=pos, force=50, maxVelocity=3.0)
            self.step_simulation()

            if check_contact:
                obj_id = self._get_contact_obj_id()
                if obj_id is not None:
                    # Create a fixed constraint to hold the object
                    self._create_grasp_constraint(obj_id)
                    # Continue closing a bit more for visual appearance
                    for _ in range(20):
                        for jid, pos in zip(self.hand_joint_ids, pinch):
                            p.setJointMotorControl2(
                                self.robot_id, jid, p.POSITION_CONTROL,
                                targetPosition=pos, force=50, maxVelocity=3.0)
                        self.step_simulation()
                    return True
        return False

    def _create_grasp_constraint(self, obj_id):
        """Create a fixed constraint between the EEF and the object."""
        self._release_grasp_constraint()

        ee_state = p.getLinkState(self.robot_id, self.eef_id)
        obj_pos, obj_orn = p.getBasePositionAndOrientation(obj_id)

        # Compute relative transform
        inv_ee_pos, inv_ee_orn = p.invertTransform(ee_state[0], ee_state[1])
        rel_pos, rel_orn = p.multiplyTransforms(inv_ee_pos, inv_ee_orn,
                                                  obj_pos, obj_orn)

        self._grasp_constraint = p.createConstraint(
            parentBodyUniqueId=self.robot_id,
            parentLinkIndex=self.eef_id,
            childBodyUniqueId=obj_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=rel_pos,
            childFramePosition=[0, 0, 0],
            parentFrameOrientation=rel_orn,
            childFrameOrientation=[0, 0, 0, 1])
        self._grasped_obj_id = obj_id

    def _release_grasp_constraint(self):
        """Release the grasp constraint if one exists."""
        if self._grasp_constraint is not None:
            p.removeConstraint(self._grasp_constraint)
            self._grasp_constraint = None
            self._grasped_obj_id = None

    def close_gripper(self, check_contact=False):
        return self.auto_close_gripper(check_contact=check_contact)

    def gripper_contact(self, bool_operator='or', force=100):
        """Check if ANY finger pad is in contact with an object."""
        contacts_per_pad = []
        for fid in self.finger_pad_ids:
            contacts = p.getContactPoints(bodyA=self.robot_id, linkIndexA=fid)
            has_obj_contact = any(c[2] in self.obj_ids for c in contacts)
            contacts_per_pad.append(has_obj_contact)

        if bool_operator == 'and':
            return all(contacts_per_pad)
        return any(contacts_per_pad)

    def _get_contact_obj_id(self):
        """Find the object that any finger pad or hand link is touching."""
        # Check all hand links (finger pads + nearby)
        check_links = list(self.hand_joint_ids)
        for fid in check_links:
            contacts = p.getContactPoints(bodyA=self.robot_id, linkIndexA=fid)
            for c in contacts:
                if c[2] in self.obj_ids:
                    return c[2]
        return None

    def check_grasped(self, obj_id):
        return self._grasp_constraint is not None and self._grasped_obj_id == obj_id

    def check_grasped_id(self):
        if self._grasp_constraint is not None and self._grasped_obj_id is not None:
            return [self._grasped_obj_id]
        return []

    def check_contact(self, id_a, id_b):
        contacts = p.getContactPoints(bodyA=id_a)
        return any(c[2] == id_b for c in contacts)

    def check_target_reached(self, obj_id):
        aabb = p.getAABB(self.target_id, -1)
        pos = p.getBasePositionAndOrientation(obj_id)[0]
        return (aabb[0][0] < pos[0] < aabb[1][0] and
                aabb[0][1] < pos[1] < aabb[1][1])

    # ──────────────────────────────────────────────────────────────────
    # Object management (identical to env.py)
    # ──────────────────────────────────────────────────────────────────

    def load_obj(self, path, name, pos, yaw, mod_orn=False, mod_stiffness=False):
        orn = p.getQuaternionFromEuler([0, 0, yaw])
        obj_id = p.loadURDF(path, pos, orn)
        aabb = p.getAABB(obj_id, -1)
        if mod_orn:
            minm, maxm = aabb[0][1], aabb[1][1]
            orn = p.getQuaternionFromEuler([0, np.pi * 0.5, yaw])
        else:
            minm, maxm = aabb[0][2], aabb[1][2]
        pos[2] += (maxm - minm) / 2
        p.resetBasePositionAndOrientation(obj_id, pos, orn)
        if mod_stiffness:
            p.changeDynamics(obj_id, -1, lateralFriction=1,
                             rollingFriction=0.001, spinningFriction=0.002,
                             restitution=0.01, contactStiffness=100000,
                             contactDamping=0.0)
        else:
            p.changeDynamics(obj_id, -1, lateralFriction=1,
                             rollingFriction=0.002, spinningFriction=0.001,
                             restitution=0.01)
        self.obj_ids.append(obj_id)
        self.obj_positions.append(pos)
        self.obj_orientations.append(orn)
        self.obj_names.append(name)
        self.obj_grasps.append(None)
        self.obj_grasp_rects.append(None)
        return obj_id, name, pos, orn

    def load_isolated_obj(self, path, name, mod_orn=False, mod_stiffness=False):
        r_x = random.uniform(self.obj_init_pos[0] - 0.1,
                             self.obj_init_pos[0] + 0.1)
        r_y = random.uniform(self.obj_init_pos[1] - 0.1,
                             self.obj_init_pos[1] + 0.1)
        yaw = random.uniform(0, np.pi)
        pos = [r_x, r_y, self.Z_TABLE_TOP + 0.2]
        obj_id, _, _, _ = self.load_obj(path, name, pos, yaw, mod_orn, mod_stiffness)
        self.dummy_simulation_steps(100)
        for _ in range(100):
            p.stepSimulation()
            if self.is_still(obj_id):
                break
        self.update_obj_states()

    def remove_obj(self, obj_id):
        idx = self.obj_ids.index(obj_id)
        self.obj_orientations.pop(idx)
        self.obj_positions.pop(idx)
        self.obj_ids.pop(idx)
        self.obj_names.pop(idx)
        self.obj_grasps.pop(idx)
        self.obj_grasp_rects.pop(idx)
        p.removeBody(obj_id)

    def remove_all_obj(self):
        for obj_id in self.obj_ids:
            p.removeBody(obj_id)
        self.obj_ids.clear()
        self.obj_positions.clear()
        self.obj_orientations.clear()
        self.obj_names.clear()
        self.obj_grasps.clear()
        self.obj_grasp_rects.clear()

    def update_obj_states(self):
        for i, obj_id in enumerate(self.obj_ids):
            pos, orn = p.getBasePositionAndOrientation(obj_id)
            self.obj_positions[i] = pos
            self.obj_orientations[i] = orn
            self.obj_grasps[i] = None
            self.obj_grasp_rects[i] = None

    def get_obj_pos(self, obj_id):
        return self.obj_positions[self.obj_ids.index(obj_id)]

    def get_obj_orn(self, obj_id):
        return self.obj_orientations[self.obj_ids.index(obj_id)]

    def get_obj_id_by_name(self, obj_name):
        return self.obj_ids[self.obj_names.index(obj_name)]

    def get_obj_states(self):
        return [{"id": i, "name": n, "pos": po, "orn": o}
                for i, n, po, o in zip(self.obj_ids, self.obj_names,
                                       self.obj_positions, self.obj_orientations)]

    def set_obj_state(self, state):
        for i, item in enumerate(state):
            p.resetBasePositionAndOrientation(item["id"], item["pos"], item["orn"])
            self.obj_grasps[i] = None
            self.obj_grasp_rects[i] = None
        self.wait_until_all_still()

    def set_obj_grasps(self, obj_id, grasps, grasp_rects):
        idx = self.obj_ids.index(obj_id)
        self.obj_grasps[idx] = grasps
        self.obj_grasp_rects[idx] = grasp_rects

    def get_obj_grasps(self, obj_id):
        return self.obj_grasps[self.obj_ids.index(obj_id)]

    def get_obj_grasp_rects(self, obj_id):
        return self.obj_grasp_rects[self.obj_ids.index(obj_id)]

    def get_obs(self, pointcloud=True):
        rgb, depth, seg = self.camera.get_cam_img()
        state = self.get_obj_states()
        state_ids = [int(x["id"]) for x in state]
        indices = np.unique(seg)
        for index in set(indices).difference(set(state_ids)):
            seg[seg == index] = 0
        result = {"image": rgb, "depth": depth, "seg": seg, "obj_ids": indices}
        if pointcloud:
            pc = self.camera.get_pointcloud().reshape(-1, 3)
            pc[:, 2] = -pc[:, 2]
            pc[:, 1] = -pc[:, 1]
            pc_hom = np.dot(self.cam_to_robot_base,
                            np.vstack([pc.T, np.ones((1, pc.shape[0]))]))
            result["points"] = pc_hom[:3, :].T
        return result

    def remove_out_of_bounds_objs(self, width=0.8, z_min=None):
        half_w = width / 2.0
        cx, cy = self.obj_init_pos
        if z_min is None:
            z_min = self.Z_TABLE_TOP - 0.2
        for obj_id in list(self.obj_ids):
            pos = self.get_obj_pos(obj_id)
            x, y, z = pos
            if (not (cx - half_w <= x <= cx + half_w) or
                not (cy - half_w <= y <= cy + half_w) or z < z_min):
                print(f"Removing object {obj_id} (out of bounds at {pos}).")
                self.remove_obj(obj_id)

    # ──────────────────────────────────────────────────────────────────
    # Grasp execution (matched API to env.py)
    # ──────────────────────────────────────────────────────────────────

    def calc_z_offset(self, gripper_opening_length):
        """Z offset: wrist needs to be above the grasp point by this much.
        The Inspire hand pinch center is ~10cm below the wrist joint."""
        return 0.10

    def grasp(self, pos, roll, gripper_opening_length, obj_height,
              debug=False, vis=False):
        """
        Execute a grasp at (x, y, z) with given roll angle.
        Matches the Environment.grasp() API.
        """
        success_grasp = False
        x, y, z = pos
        z -= self.FINGER_LENGTH
        z = np.clip(z, *self.ee_position_limit[2])

        # Open hand
        self.move_gripper(0.085, step=30)

        # Move above target (no orientation constraint for better reach)
        self.move_ee([x, y, self.GRIPPER_MOVING_HEIGHT, None])

        # Lower to grasp position (with orientation for grasp alignment)
        orn = p.getQuaternionFromEuler([roll, np.pi / 2, 0.0])
        z_offset = self.calc_z_offset(gripper_opening_length)
        self.move_ee([x, y, z + z_offset, orn])

        # Close hand
        self.auto_close_gripper(check_contact=True)
        for _ in range(40):
            self.step_simulation()

        # Lift (no orientation constraint)
        self.move_ee([x, y, self.GRIPPER_MOVING_HEIGHT, None])

        grasped = self.check_grasped_id()
        if len(grasped) == 1:
            success_grasp = True
            return success_grasp, grasped[0]

        return False, None

    def pick_obj_by_id(self, obj_id, vis=False, grasp_indices=None):
        success_grasp, grasped_obj_id = False, None
        idx = self.obj_ids.index(obj_id)
        grasps = self.obj_grasps[idx]
        assert grasps is not None, "First set grasps with env.set_obj_grasps()"

        if grasp_indices is not None:
            grasps = [grasps[i] for i in grasp_indices]

        for j, g in enumerate(grasps):
            x, y, z, yaw, opening_len, obj_height = g
            success_grasp, grasped_obj_id = self.grasp(
                (x, y, z), yaw, opening_len, obj_height)

            if success_grasp:
                if grasped_obj_id != obj_id:
                    print(f"Grasped wrong object")
                    return False, obj_id, g
                return True, obj_id, g

            if j >= self.N_GRASP_ATTEMPTS:
                return False, obj_id, None

            print("Grasping failed. Retrying...")

        return success_grasp, grasped_obj_id, None

    def put_obj_in_tray(self, obj_id, debug=False, vis=False, grasp_indices=None):
        success_grasp, success_target = False, False
        success_grasp, grasped_obj_id, grasp = self.pick_obj_by_id(
            obj_id, vis=vis, grasp_indices=grasp_indices)
        if not success_grasp:
            return False, False

        x, y, z, yaw, opening_len, obj_height = grasp
        z_offset = self.calc_z_offset(opening_len)
        y_drop = self.TARGET_ZONE_POS[2] + z_offset + obj_height + 0.15

        # Transit to tray (no orn constraint for reach)
        self.move_ee([self.TARGET_ZONE_POS[0], self.TARGET_ZONE_POS[1],
                      self.GRIPPER_MOVING_HEIGHT, None])
        self.move_ee([self.TARGET_ZONE_POS[0], self.TARGET_ZONE_POS[1],
                      y_drop, None])
        self.move_gripper(0.085, step=30)
        self.move_ee([self.TARGET_ZONE_POS[0], self.TARGET_ZONE_POS[1],
                      self.GRIPPER_MOVING_HEIGHT, None])

        for _ in range(20):
            self.step_simulation()

        if self.check_target_reached(grasped_obj_id):
            success_target = True
        return success_grasp, success_target

    def put_obj_in_free_space(self, obj_id, debug=False, vis=False, grasp_indices=None):
        target_candidates = self.get_placement_points(obj_id)
        if len(target_candidates) == 0:
            return False, False
        obj_pos = np.asarray(self.get_obj_pos(obj_id))
        chosen_idx = np.argsort(
            np.linalg.norm(target_candidates - obj_pos, axis=1))[1]
        target_pos = target_candidates[chosen_idx]
        return self.put_obj_in_loc(obj_id, target_pos,
                                   grasp_indices=grasp_indices, vis=vis)

    def put_obj_in_loc(self, obj_id, target_loc, vis=False, grasp_indices=None):
        success_grasp, grasped_obj_id, grasp = self.pick_obj_by_id(
            obj_id, vis=vis, grasp_indices=grasp_indices)
        if not success_grasp:
            return False, False
        success_target = self.place(target_loc, grasp, vis=vis)
        return success_grasp, success_target

    def place(self, target_loc, grasp, vis=False):
        try:
            grasped_obj_id = self.check_grasped_id()[0]
        except:
            return False
        x, y, z, yaw, opening_len, obj_height = grasp
        z_offset = self.calc_z_offset(opening_len)
        y_final = min(1.0, target_loc[2]) + obj_height + z_offset
        self.move_ee([target_loc[0], target_loc[1], y_final, None])
        self.move_gripper(0.085, step=30)
        self.move_ee([target_loc[0], target_loc[1],
                      self.GRIPPER_MOVING_HEIGHT, None])
        for _ in range(20):
            self.step_simulation()
        return self.check_target_loc_reached(grasped_obj_id, target_loc)

    def check_target_loc_reached(self, obj_id, pos):
        if obj_id is None:
            return False
        (x, y, z), _ = p.getBasePositionAndOrientation(obj_id)
        return abs(pos[0] - x) < 0.1 and abs(pos[1] - y) < 0.1

    def get_placement_points(self, target_index, num_samples=40):
        obs = self.get_obs()
        xyz = self.camera.get_pointcloud()
        seg = obs["seg"]
        target_mask = (seg == target_index).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(target_mask)
        free_mask = (seg == 0).astype(np.uint8)
        kernel = np.ones((w, h) if w > 0 and h > 0 else (10, 10), np.uint8)
        eroded = cv2.erode(free_mask, kernel, iterations=1)
        pts = np.column_stack(np.where(eroded == 1))
        if len(pts) > 0:
            sampled = pts[np.random.choice(len(pts), min(num_samples, len(pts)), replace=False)]
            ys, xs = zip(*sampled)
            world = xyz[ys, xs, :]
            world[:, 2] = -world[:, 2]
            world[:, 1] = -world[:, 1]
            hom = np.dot(self.cam_to_robot_base,
                         np.vstack([world.T, np.ones((1, world.shape[0]))]))
            return hom[:3, :].T
        return []

    # ──────────────────────────────────────────────────────────────────
    # Drawing (stubs for compatibility)
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def draw_predicted_grasp(grasps, color=[0, 0, 1], lineIDs=[]):
        x, y, z, yaw, opening_len, obj_height = grasps
        gripper_size = opening_len + 0.02
        finger_size = 0.04
        lineIDs.append(p.addUserDebugLine([x, y, z], [x, y, z + 0.15], color, lineWidth=6))
        lineIDs.append(p.addUserDebugLine(
            [x - gripper_size * math.sin(yaw), y - gripper_size * math.cos(yaw), z],
            [x + gripper_size * math.sin(yaw), y + gripper_size * math.cos(yaw), z],
            color, lineWidth=6))
        return lineIDs

    @staticmethod
    def remove_drawing(lineIDs):
        for line in lineIDs:
            p.removeUserDebugItem(line)

    def close(self):
        p.disconnect(self.physicsClient)
