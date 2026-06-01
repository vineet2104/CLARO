"""
Benchmark Blender rendering FPS: Cycles vs EEVEE at various settings.

Tests:
- Cycles: 4, 8, 16, 32, 64 samples (with/without denoise)
- EEVEE: default settings, various sample counts
- Multiple resolutions: 256x256, 480x360, 640x480

Reports wall-clock time per frame and effective FPS.

Usage:
    blender --background --python scripts/run_server.py
    uv run python scripts/benchmark_fps.py
"""

import sys
import os
import time
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pybullet as p
import pybullet_data
from robo_blender.client.bridge_client import BridgeClient

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT, "output", "benchmark")
os.makedirs(OUT, exist_ok=True)


def setup_pybullet():
    pc = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    plane_id = p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)
    num_joints = p.getNumJoints(robot_id, physicsClientId=pc)

    # Move to an interesting pose
    targets = [0.3, 0.8, -0.2, -1.2, 0.5, 0.6, 0.0]
    for j in range(min(num_joints, len(targets))):
        p.setJointMotorControl2(robot_id, j, p.POSITION_CONTROL,
                                targetPosition=targets[j], force=300.0,
                                physicsClientId=pc)
    for _ in range(240):
        p.stepSimulation(physicsClientId=pc)

    return pc, robot_id, plane_id, num_joints


def load_scene(client, pc, robot_id, plane_id):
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

    # Lighting + camera
    client.configure_lighting(preset="studio", intensity_multiplier=1.0)
    client.set_camera(
        eye=[2.0, -1.5, 1.8], target=[0, 0, 0.5],
        fov=50.0, near=0.05, far=50.0,
        resolution=[640, 480],
    )


def send_transforms(client, pc, robot_id):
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


def benchmark_render(client, pc, robot_id, engine, samples, denoise, resolution, n_frames=5):
    """Render n_frames, return (avg_time_ms, fps, first_frame_path)."""
    W, H = resolution
    client.set_camera(
        eye=[2.0, -1.5, 1.8], target=[0, 0, 0.5],
        fov=50.0, near=0.05, far=50.0,
        resolution=[W, H],
    )

    times = []
    first_path = None
    num_joints = p.getNumJoints(robot_id, physicsClientId=pc)

    for i in range(n_frames):
        # Slightly different pose each frame to avoid caching
        jitter = np.random.uniform(-0.05, 0.05, num_joints)
        base_targets = [0.3, 0.8, -0.2, -1.2, 0.5, 0.6, 0.0]
        for j in range(min(num_joints, len(base_targets))):
            p.setJointMotorControl2(robot_id, j, p.POSITION_CONTROL,
                                    targetPosition=base_targets[j] + jitter[j],
                                    force=300.0, physicsClientId=pc)
        for _ in range(20):
            p.stepSimulation(physicsClientId=pc)

        send_transforms(client, pc, robot_id)

        tag = f"{engine}_{samples}s_{'dn' if denoise else 'nodn'}_{W}x{H}"
        path = os.path.join(OUT, f"{tag}_f{i}.png")

        t0 = time.perf_counter()
        client.render_frame(path, samples=samples, engine=engine, denoise=denoise)
        t1 = time.perf_counter()

        times.append(t1 - t0)
        if i == 0:
            first_path = path

    # Drop first frame (warmup/compilation)
    if len(times) > 1:
        render_times = times[1:]
    else:
        render_times = times

    avg_ms = np.mean(render_times) * 1000
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0
    return avg_ms, fps, first_path


def benchmark_pybullet(pc, robot_id, resolution, n_frames=10):
    """Benchmark PyBullet rendering."""
    W, H = resolution
    view = p.computeViewMatrix([2.0, -1.5, 1.8], [0, 0, 0.5], [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(50.0, W / H, 0.05, 50.0)

    times = []
    for i in range(n_frames):
        t0 = time.perf_counter()
        p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER,
                         physicsClientId=pc)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    avg_ms = np.mean(times) * 1000
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0
    return avg_ms, fps


def main():
    print("\n" + "=" * 70)
    print("  Blender Rendering Benchmark — Cycles vs EEVEE")
    print("=" * 70 + "\n")

    np.random.seed(42)

    # Setup
    print("[1] Setting up PyBullet...")
    pc, robot_id, plane_id, num_joints = setup_pybullet()

    print("[2] Connecting to Blender...")
    client = BridgeClient()
    client.connect(retries=15, delay=1.0)
    assert client.ping()

    print("[3] Loading scene...")
    load_scene(client, pc, robot_id, plane_id)

    # Resolutions to test
    resolutions = [
        (256, 256),
        (480, 360),
        (640, 480),
    ]

    # Test configs: (engine, samples, denoise)
    configs = [
        # Cycles
        ("CYCLES", 1,  False),
        ("CYCLES", 2,  False),
        ("CYCLES", 4,  False),
        ("CYCLES", 4,  True),
        ("CYCLES", 8,  False),
        ("CYCLES", 8,  True),
        ("CYCLES", 16, True),
        ("CYCLES", 32, True),
        ("CYCLES", 64, True),
        # EEVEE
        ("EEVEE", 1,  False),
        ("EEVEE", 16, False),
        ("EEVEE", 32, False),
        ("EEVEE", 64, False),
    ]

    results = []

    # PyBullet baseline
    print("\n[4] PyBullet baseline...")
    for W, H in resolutions:
        avg_ms, fps = benchmark_pybullet(pc, robot_id, (W, H), n_frames=10)
        label = f"PyBullet TinyRenderer"
        results.append((label, "-", "-", W, H, avg_ms, fps))
        print(f"  {label:40s} {W}x{H}  {avg_ms:8.1f} ms  {fps:6.1f} FPS")

    # Blender benchmarks
    print("\n[5] Blender benchmarks (5 frames each, first is warmup)...")
    for engine, samples, denoise in configs:
        for W, H in resolutions:
            dn_str = "denoise" if denoise else "raw"
            eng_short = "Cycles" if engine == "CYCLES" else "EEVEE"
            label = f"{eng_short} {samples}spp {dn_str}"

            try:
                avg_ms, fps, path = benchmark_render(
                    client, pc, robot_id, engine, samples, denoise, (W, H), n_frames=5
                )
                results.append((label, engine, samples, W, H, avg_ms, fps))
                print(f"  {label:40s} {W}x{H}  {avg_ms:8.1f} ms  {fps:6.1f} FPS")
            except Exception as e:
                print(f"  {label:40s} {W}x{H}  FAILED: {e}")
                results.append((label, engine, samples, W, H, -1, 0))

    # Summary table
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    print(f"  {'Config':<35s} {'Res':>9s} {'Time(ms)':>10s} {'FPS':>8s} {'Viable?':>8s}")
    print("  " + "-" * 68)
    for label, engine, samples, w, h, avg_ms, fps in results:
        if avg_ms < 0:
            viable = "ERR"
        elif fps >= 30:
            viable = "RT"       # real-time
        elif fps >= 10:
            viable = "FAST"     # fast enough for some loops
        elif fps >= 1:
            viable = "SLOW"
        else:
            viable = "BATCH"

        time_str = f"{avg_ms:.1f}" if avg_ms >= 0 else "FAIL"
        fps_str = f"{fps:.1f}" if fps > 0 else "-"
        print(f"  {label:<35s} {w}x{h:>4d} {time_str:>10s} {fps_str:>8s} {viable:>8s}")

    print()
    print("  Legend: RT=real-time(30+fps) FAST=usable(10+fps) SLOW(<10fps) BATCH(<1fps)")
    print()

    # Save results to file
    results_path = os.path.join(OUT, "benchmark_results.txt")
    with open(results_path, "w") as f:
        f.write(f"{'Config':<35s} {'Res':>9s} {'Time(ms)':>10s} {'FPS':>8s}\n")
        f.write("-" * 65 + "\n")
        for label, engine, samples, w, h, avg_ms, fps in results:
            time_str = f"{avg_ms:.1f}" if avg_ms >= 0 else "FAIL"
            fps_str = f"{fps:.1f}" if fps > 0 else "-"
            f.write(f"{label:<35s} {w}x{h:>4d} {time_str:>10s} {fps_str:>8s}\n")
    print(f"  Results saved to {results_path}")

    # Cleanup
    client.shutdown()
    p.disconnect()
    print("\n=== Benchmark complete ===\n")


if __name__ == "__main__":
    main()
