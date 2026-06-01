"""
Side-by-side comparison video: PyBullet (left) | Blender (right)

Same camera, same robot poses — renders each frame from both engines
and stitches them into a comparison video.

Usage:
    # Start Blender server first:
    blender --background --python scripts/run_server.py
    # Then run:
    uv run python scripts/comparison_video.py
"""

import sys
import os
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pybullet as p
import pybullet_data
from PIL import Image, ImageDraw, ImageFont

from robo_blender.client.bridge_client import BridgeClient

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT, "output", "comparison_video")
FRAMES_DIR = os.path.join(OUT, "frames")
os.makedirs(FRAMES_DIR, exist_ok=True)

# --- Config ---
NUM_POSES = 8
SIM_STEPS = 120
FRAMES_PER_POSE = 6
W, H = 480, 360
RENDER_SAMPLES = 16
FPS = 12
NEAR, FAR = 0.05, 50.0
FOV = 50.0

CAM_RADIUS = 2.2
CAM_HEIGHT = 1.5
CAM_TARGET = [0.0, 0.0, 0.5]
CAM_UP = [0, 0, 1]


def get_joint_limits(pc, robot_id, n):
    limits = []
    for i in range(n):
        info = p.getJointInfo(robot_id, i, physicsClientId=pc)
        limits.append((info[8], info[9]))
    return limits


def random_joint_positions(limits, rng):
    return [rng.uniform(lo * 0.7, hi * 0.7) for lo, hi in limits]


def load_robot_to_blender(client, pc, robot_id):
    shapes = p.getVisualShapeData(robot_id, physicsClientId=pc)
    for shape in shapes:
        link_index = shape[1]
        mesh_path = shape[4].decode("utf-8") if shape[4] else ""
        rgba = list(shape[7])

        if link_index == -1:
            pos, orn = p.getBasePositionAndOrientation(robot_id, physicsClientId=pc)
        else:
            state = p.getLinkState(robot_id, link_index, physicsClientId=pc)
            pos, orn = state[4], state[5]

        link_name = "base"
        if link_index >= 0:
            jinfo = p.getJointInfo(robot_id, link_index, physicsClientId=pc)
            link_name = jinfo[12].decode("utf-8")

        mesh_type = "obj"
        if mesh_path.endswith(".stl"):
            mesh_type = "stl"
        elif mesh_path.endswith(".dae"):
            mesh_type = "dae"

        client.load_body(
            body_id=robot_id, link_index=link_index,
            mesh_path=mesh_path, mesh_type=mesh_type,
            position=list(pos), orientation_xyzw=list(orn),
            scale=[1, 1, 1], rgba=rgba,
            body_name="kuka", link_name=link_name,
        )


def send_robot_transforms(client, pc, robot_id):
    shapes = p.getVisualShapeData(robot_id, physicsClientId=pc)
    updates = []
    for shape in shapes:
        link_index = shape[1]
        if link_index == -1:
            pos, orn = p.getBasePositionAndOrientation(robot_id, physicsClientId=pc)
        else:
            state = p.getLinkState(robot_id, link_index, physicsClientId=pc)
            pos, orn = state[4], state[5]
        updates.append({
            "body_id": robot_id, "link_index": link_index,
            "position": list(pos), "orientation_xyzw": list(orn),
        })
    client.batch_update_transforms(updates)


def render_pybullet(pc, eye, target):
    view = p.computeViewMatrix(eye, target, CAM_UP)
    proj = p.computeProjectionMatrixFOV(FOV, W / H, NEAR, FAR)
    _, _, rgb, _, _ = p.getCameraImage(
        W, H, view, proj,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=pc,
    )
    return np.array(rgb, dtype=np.uint8).reshape(H, W, 4)[:, :, :3]


def make_comparison(pb_img, bl_path, frame_num, total):
    """Create side-by-side: PyBullet left, Blender right, with labels."""
    bl_img = np.array(Image.open(bl_path).convert("RGB"))

    gap = 4
    header = 32
    total_w = W * 2 + gap
    total_h = H + header

    comp = Image.new("RGB", (total_w, total_h), (25, 25, 25))
    comp.paste(Image.fromarray(pb_img), (0, header))
    comp.paste(Image.fromarray(bl_img), (W + gap, header))

    draw = ImageDraw.Draw(comp)
    draw.text((W // 2 - 30, 6), "PyBullet", fill=(200, 200, 200))
    draw.text((W + gap + W // 2 - 25, 6), "Blender", fill=(200, 200, 200))
    draw.text((total_w - 80, 6), f"{frame_num + 1}/{total}", fill=(120, 120, 120))

    return np.array(comp)


def main():
    print("\n=== Side-by-Side Comparison Video ===\n")
    rng = np.random.RandomState(42)
    total_frames = NUM_POSES * FRAMES_PER_POSE

    # --- PyBullet ---
    print("[1] PyBullet setup...")
    pc = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 240.0)

    plane_id = p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)
    num_joints = p.getNumJoints(robot_id, physicsClientId=pc)
    joint_limits = get_joint_limits(pc, robot_id, num_joints)

    for _ in range(50):
        p.stepSimulation(physicsClientId=pc)

    # --- Blender ---
    print("[2] Blender setup...")
    client = BridgeClient()
    client.connect(retries=15, delay=1.0)
    assert client.ping()

    client.clear_scene()

    # Ground
    client.load_body(
        body_id=plane_id, link_index=-1,
        mesh_type="primitive", position=[0, 0, 0], orientation_xyzw=[0, 0, 0, 1],
        rgba=[0.9, 0.9, 0.95, 1.0],
        body_name="ground", link_name="plane",
        primitive_type="checker_plane", primitive_dims=[100, 100],
    )

    # Robot
    print("[3] Loading robot...")
    load_robot_to_blender(client, pc, robot_id)
    client.configure_lighting(preset="studio", intensity_multiplier=1.0)

    # --- Render loop ---
    print(f"[4] Rendering {total_frames} frames (PyBullet + Blender)...")
    comparison_frames = []
    frame_num = 0

    for pose_idx in range(NUM_POSES):
        target_joints = random_joint_positions(joint_limits, rng)

        for j in range(num_joints):
            p.setJointMotorControl2(
                robot_id, j, p.POSITION_CONTROL,
                targetPosition=target_joints[j],
                force=300.0, maxVelocity=2.0,
                physicsClientId=pc,
            )

        steps_per_frame = max(1, SIM_STEPS // FRAMES_PER_POSE)

        for sub in range(FRAMES_PER_POSE):
            for _ in range(steps_per_frame):
                p.stepSimulation(physicsClientId=pc)

            # Camera orbit
            angle = (frame_num / total_frames) * 2 * math.pi
            cam_eye = [
                CAM_RADIUS * math.cos(angle),
                CAM_RADIUS * math.sin(angle),
                CAM_HEIGHT,
            ]

            # PyBullet render
            pb_img = render_pybullet(pc, cam_eye, CAM_TARGET)

            # Blender: set camera, send transforms, render
            client.set_camera(
                eye=cam_eye, target=CAM_TARGET,
                fov=FOV, near=NEAR, far=FAR,
                resolution=[W, H],
            )
            send_robot_transforms(client, pc, robot_id)

            bl_path = os.path.join(FRAMES_DIR, f"bl_{frame_num:04d}.png")
            client.render_frame(bl_path, samples=RENDER_SAMPLES, engine="CYCLES", denoise=True)

            # Make comparison
            comp = make_comparison(pb_img, bl_path, frame_num, total_frames)
            comparison_frames.append(comp)

            # Save comparison frame
            comp_path = os.path.join(FRAMES_DIR, f"comp_{frame_num:04d}.png")
            Image.fromarray(comp).save(comp_path)

            print(f"  Frame {frame_num + 1}/{total_frames}")
            frame_num += 1

    # --- Stitch video ---
    print(f"\n[5] Stitching {len(comparison_frames)} frames...")
    import imageio.v3 as iio

    video_path = os.path.join(OUT, "comparison.mp4")
    iio.imwrite(video_path, np.stack(comparison_frames), fps=FPS,
                codec="libx264", plugin="pyav")
    size_kb = os.path.getsize(video_path) / 1024
    print(f"  Video: {video_path} ({size_kb:.0f} KB)")

    # Cleanup
    client.shutdown()
    p.disconnect()
    print(f"\n=== Done! {total_frames} frames, {total_frames / FPS:.1f}s ===\n")


if __name__ == "__main__":
    main()
