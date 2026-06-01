"""
Generate a video of a Kuka IIWA robot moving through random poses.

1. Load robot + ground into Blender via the bridge
2. Generate random joint targets, simulate in PyBullet
3. Send transforms to Blender and render each frame
4. Stitch frames into an MP4 video

Usage:
    # Start Blender server first:
    blender --background --python scripts/run_server.py
    # Then run:
    uv run python scripts/random_motion_video.py
"""

import sys
import os
import math
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pybullet as p
import pybullet_data

from robo_blender.client.bridge_client import BridgeClient

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT, "output", "random_motion")
FRAMES_DIR = os.path.join(OUT, "frames")
os.makedirs(FRAMES_DIR, exist_ok=True)

# --- Config ---
NUM_POSES = 8          # number of random target poses
SIM_STEPS = 120        # simulation steps between keyframes
FRAMES_PER_POSE = 6    # render N frames during transition to each pose
RENDER_W, RENDER_H = 640, 480
RENDER_SAMPLES = 16    # low for speed
FPS = 12

# Camera orbits slowly around the robot
CAM_RADIUS = 2.2
CAM_HEIGHT = 1.5
CAM_TARGET = [0.0, 0.0, 0.5]


def get_joint_limits(physics_client, robot_id, num_joints):
    """Get (lower, upper) limits for each joint."""
    limits = []
    for i in range(num_joints):
        info = p.getJointInfo(robot_id, i, physicsClientId=physics_client)
        limits.append((info[8], info[9]))
    return limits


def random_joint_positions(limits, rng):
    """Generate random joint positions within limits."""
    return [rng.uniform(lo * 0.7, hi * 0.7) for lo, hi in limits]


def load_robot_to_blender(client, physics_client, robot_id, body_name="kuka"):
    """Send all visual shapes of the robot to Blender."""
    shapes = p.getVisualShapeData(robot_id, physicsClientId=physics_client)
    for shape in shapes:
        link_index = shape[1]
        mesh_path = shape[4].decode("utf-8") if shape[4] else ""
        rgba = list(shape[7])

        # Get world transform
        if link_index == -1:
            pos, orn = p.getBasePositionAndOrientation(robot_id, physicsClientId=physics_client)
        else:
            state = p.getLinkState(robot_id, link_index, physicsClientId=physics_client)
            pos, orn = state[4], state[5]

        # Link name
        link_name = "base"
        if link_index >= 0:
            joint_info = p.getJointInfo(robot_id, link_index, physicsClientId=physics_client)
            link_name = joint_info[12].decode("utf-8")

        # Determine mesh type
        mesh_type = "obj"
        if mesh_path.endswith(".stl"):
            mesh_type = "stl"
        elif mesh_path.endswith(".dae"):
            mesh_type = "dae"

        client.load_body(
            body_id=robot_id,
            link_index=link_index,
            mesh_path=mesh_path,
            mesh_type=mesh_type,
            position=list(pos),
            orientation_xyzw=list(orn),
            scale=[1, 1, 1],
            rgba=rgba,
            body_name=body_name,
            link_name=link_name,
        )


def send_robot_transforms(client, physics_client, robot_id):
    """Send current robot link transforms to Blender."""
    shapes = p.getVisualShapeData(robot_id, physicsClientId=physics_client)
    updates = []
    for shape in shapes:
        link_index = shape[1]
        if link_index == -1:
            pos, orn = p.getBasePositionAndOrientation(robot_id, physicsClientId=physics_client)
        else:
            state = p.getLinkState(robot_id, link_index, physicsClientId=physics_client)
            pos, orn = state[4], state[5]
        updates.append({
            "body_id": robot_id,
            "link_index": link_index,
            "position": list(pos),
            "orientation_xyzw": list(orn),
        })
    client.batch_update_transforms(updates)


def main():
    print("\n=== Random Robot Motion Video ===\n")
    rng = np.random.RandomState(42)

    # --- PyBullet setup ---
    print("[1] Setting up PyBullet simulation...")
    pc = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 240.0)

    plane_id = p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)
    num_joints = p.getNumJoints(robot_id, physicsClientId=pc)
    joint_limits = get_joint_limits(pc, robot_id, num_joints)

    # Let physics settle
    for _ in range(50):
        p.stepSimulation(physicsClientId=pc)

    # --- Blender setup ---
    print("[2] Connecting to Blender bridge...")
    client = BridgeClient()
    client.connect(retries=15, delay=1.0)
    assert client.ping(), "Bridge not responding"

    client.clear_scene()

    # Ground plane
    client.load_body(
        body_id=plane_id, link_index=-1,
        mesh_type="primitive",
        position=[0, 0, 0],
        orientation_xyzw=[0, 0, 0, 1],
        rgba=[0.9, 0.9, 0.95, 1.0],
        body_name="ground", link_name="plane",
        primitive_type="checker_plane",
        primitive_dims=[100, 100],
    )

    # Load robot meshes
    print("[3] Loading robot into Blender...")
    load_robot_to_blender(client, pc, robot_id)

    # Lighting
    client.configure_lighting(preset="studio", intensity_multiplier=1.0)

    # --- Generate motion and render frames ---
    print(f"[4] Generating {NUM_POSES} random poses, rendering frames...")
    frame_paths = []
    frame_num = 0
    total_frames = NUM_POSES * FRAMES_PER_POSE

    for pose_idx in range(NUM_POSES):
        # Random target
        target_joints = random_joint_positions(joint_limits, rng)

        # Apply position control
        for j in range(num_joints):
            p.setJointMotorControl2(
                robot_id, j, p.POSITION_CONTROL,
                targetPosition=target_joints[j],
                force=300.0,
                maxVelocity=2.0,
                physicsClientId=pc,
            )

        # Simulate in sub-steps, rendering at intervals
        steps_per_frame = max(1, SIM_STEPS // FRAMES_PER_POSE)
        for sub in range(FRAMES_PER_POSE):
            for _ in range(steps_per_frame):
                p.stepSimulation(physicsClientId=pc)

            # Camera orbit
            angle = (frame_num / total_frames) * 2 * math.pi
            cam_x = CAM_RADIUS * math.cos(angle)
            cam_y = CAM_RADIUS * math.sin(angle)
            cam_eye = [cam_x, cam_y, CAM_HEIGHT]

            client.set_camera(
                eye=cam_eye, target=CAM_TARGET,
                fov=50.0, near=0.05, far=50.0,
                resolution=[RENDER_W, RENDER_H],
            )

            # Send transforms
            send_robot_transforms(client, pc, robot_id)

            # Render
            frame_path = os.path.join(FRAMES_DIR, f"frame_{frame_num:04d}.png")
            client.render_frame(frame_path, samples=RENDER_SAMPLES, engine="CYCLES", denoise=True)
            frame_paths.append(frame_path)

            print(f"  Frame {frame_num + 1}/{total_frames} (pose {pose_idx + 1}/{NUM_POSES})")
            frame_num += 1

    # --- Stitch into video ---
    print(f"\n[5] Stitching {len(frame_paths)} frames into video...")
    import imageio.v3 as iio
    from PIL import Image

    video_path = os.path.join(OUT, "random_motion.mp4")
    frames = []
    for fp in frame_paths:
        img = np.array(Image.open(fp).convert("RGB"))
        frames.append(img)

    iio.imwrite(video_path, np.stack(frames), fps=FPS, codec="libx264",
                plugin="pyav")
    file_size = os.path.getsize(video_path)
    print(f"  Video: {video_path} ({file_size / 1024:.0f} KB)")

    # Cleanup
    client.shutdown()
    p.disconnect()
    print(f"\n=== Done! {total_frames} frames, {total_frames / FPS:.1f}s video ===\n")


if __name__ == "__main__":
    main()
