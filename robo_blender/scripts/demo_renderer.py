"""
Demo: BlenderRenderer as drop-in for pybullet.getCameraImage()

Shows the minimal code change needed to switch from PyBullet's built-in
renderer to Blender's EEVEE/Cycles.

Usage:
    BLENDER=/path/to/blender uv run python scripts/demo_renderer.py
"""

import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pybullet as p
import pybullet_data
from PIL import Image

from robo_blender import BlenderRenderer

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "output", "renderer_demo")
os.makedirs(OUT, exist_ok=True)


def main():
    print("\n=== BlenderRenderer Demo ===\n")

    # --- Standard PyBullet setup (unchanged) ---
    pc = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    plane = p.loadURDF("plane.urdf")
    robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)

    # Small colored cubes near the robot
    for pos, color in [
        ([0.4, -0.2, 0.05], [0.85, 0.2, 0.15, 1]),   # red
        ([0.3,  0.3, 0.05], [0.2, 0.6, 0.9, 1]),      # blue
        ([0.55, 0.1, 0.05], [0.2, 0.8, 0.3, 1]),      # green
    ]:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.05])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.05],
                                  rgbaColor=color)
        p.createMultiBody(baseMass=0.1, baseCollisionShapeIndex=col,
                          baseVisualShapeIndex=vis, basePosition=pos)

    # Move robot to interesting pose
    targets = [0.4, 0.9, -0.3, -1.0, 0.6, 0.5, 0.0]
    for j in range(min(p.getNumJoints(robot), len(targets))):
        p.setJointMotorControl2(robot, j, p.POSITION_CONTROL,
                                targetPosition=targets[j], force=300)
    for _ in range(240):
        p.stepSimulation()

    # Camera parameters (same for both renderers)
    W, H = 640, 480
    view = p.computeViewMatrix([1.5, -1.2, 1.2], [0, 0, 0.4], [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(50.0, W / H, 0.05, 50.0)

    # ------------------------------------------------------------------
    # 1. PyBullet native render
    # ------------------------------------------------------------------
    print("[1] PyBullet render...")
    t0 = time.perf_counter()
    w, h, rgb_pb, depth_pb, seg_pb = p.getCameraImage(
        W, H, view, proj, renderer=p.ER_TINY_RENDERER,
    )
    t_pb = time.perf_counter() - t0
    print(f"    {t_pb*1000:.1f} ms  |  rgb: {rgb_pb.shape} {rgb_pb.dtype}")

    img_pb = Image.fromarray(rgb_pb[:, :, :3])
    img_pb.save(os.path.join(OUT, "pybullet.png"))

    # ------------------------------------------------------------------
    # 2. BlenderRenderer — drop-in replacement
    # ------------------------------------------------------------------
    print("[2] BlenderRenderer (EEVEE)...")

    # *** This is the only change: create renderer, call getCameraImage ***
    renderer = BlenderRenderer(
        engine="EEVEE",
        physicsClientId=pc,
    )

    # First call triggers scene sync (slower)
    t0 = time.perf_counter()
    w, h, rgb_bl, depth_bl, seg_bl = renderer.getCameraImage(W, H, view, proj)
    t_first = time.perf_counter() - t0
    print(f"    First frame: {t_first*1000:.1f} ms (includes scene sync)")
    print(f"    rgb: {rgb_bl.shape} {rgb_bl.dtype}")

    img_bl = Image.fromarray(rgb_bl[:, :, :3])
    img_bl.save(os.path.join(OUT, "blender_eevee.png"))

    # Subsequent calls are faster (no sync)
    times = []
    for i in range(5):
        t0 = time.perf_counter()
        w, h, rgb_bl, depth_bl, seg_bl = renderer.getCameraImage(W, H, view, proj)
        times.append(time.perf_counter() - t0)

    avg_ms = np.mean(times) * 1000
    fps = 1000.0 / avg_ms
    print(f"    Steady-state: {avg_ms:.1f} ms ({fps:.1f} FPS)")

    # ------------------------------------------------------------------
    # 3. Cycles render for comparison
    # ------------------------------------------------------------------
    print("[3] BlenderRenderer (Cycles 16spp+denoise)...")
    renderer.engine = "CYCLES"
    renderer.samples = 16
    renderer.denoise = True

    t0 = time.perf_counter()
    w, h, rgb_cy, depth_cy, seg_cy = renderer.getCameraImage(W, H, view, proj)
    t_cy = time.perf_counter() - t0
    print(f"    {t_cy*1000:.1f} ms")

    img_cy = Image.fromarray(rgb_cy[:, :, :3])
    img_cy.save(os.path.join(OUT, "blender_cycles.png"))

    # ------------------------------------------------------------------
    # 4. Side-by-side comparison
    # ------------------------------------------------------------------
    print("[4] Creating comparison...")
    gap = 4
    header = 32
    total_w = W * 3 + gap * 2
    total_h = H + header

    comp = Image.new("RGB", (total_w, total_h), (25, 25, 25))
    comp.paste(img_pb, (0, header))
    comp.paste(img_bl, (W + gap, header))
    comp.paste(img_cy, (W * 2 + gap * 2, header))

    from PIL import ImageDraw
    draw = ImageDraw.Draw(comp)
    draw.text((W // 2 - 40, 8), "PyBullet", fill=(200, 200, 200))
    draw.text((W + gap + W // 2 - 25, 8), "EEVEE", fill=(200, 200, 200))
    draw.text((W * 2 + gap * 2 + W // 2 - 30, 8), "Cycles", fill=(200, 200, 200))
    comp.save(os.path.join(OUT, "comparison.png"))

    print(f"\n    Output: {OUT}/")
    print(f"    PyBullet:  {t_pb*1000:.1f} ms")
    print(f"    EEVEE:     {avg_ms:.1f} ms ({fps:.1f} FPS)")
    print(f"    Cycles:    {t_cy*1000:.1f} ms")

    renderer.close()
    p.disconnect()
    print("\n=== Done ===\n")


if __name__ == "__main__":
    main()
