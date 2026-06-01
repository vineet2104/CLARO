#!/usr/bin/env python3
"""
Render .blend animation files to MP4 using Blender in background mode.

Usage:
    # Single file (third-person view by default):
    python render_blend_to_mp4.py path/to/manipulation.blend

    # All .blend files in a rollout directory:
    python render_blend_to_mp4.py rollouts/rollout_vlm_20260404_*/

    # Use the original top-down camera saved in the .blend:
    python render_blend_to_mp4.py rollouts/... --camera topdown

    # Faster render (every 6th frame):
    python render_blend_to_mp4.py rollouts/... --frame_step 6

Requires: Blender 4.4+ and ffmpeg on PATH.

Strategy: Blender renders PNG frames → ffmpeg stitches to H.264 MP4.
This avoids Blender's FFMPEG build dependency which is missing in some builds.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

# ── Camera presets ────────────────────────────────────────────────────
# Each preset: (eye_xyz, target_xyz, fov_degrees)
# Coordinate system: X=right, Y=forward(into scene), Z=up
# Scene layout: objects table at ~(0.05, -0.52, 0.785),
#               robot base at origin, tray at (0.7, 0, 0.785)
CAMERA_PRESETS = {
    # Third-person: sees objects, robot arm, and tray from front-left
    "thirdperson": {
        "eye":    (-0.55, -1.45, 1.65),
        "target": ( 0.20, -0.20, 0.80),
        "fov":    55,
    },
    # Top-down: the perception camera used during experiments
    "topdown": {
        "eye":    (0.05, -0.52, 1.90),
        "target": (0.05, -0.52, 0.785),
        "fov":    40,
    },
    # Side view: looking from the right side
    "side": {
        "eye":    (1.10, -0.50, 1.30),
        "target": (0.15, -0.35, 0.85),
        "fov":    50,
    },
}

# ── Blender render script (injected as string) ───────────────────────
# This runs inside Blender's Python environment.
# Arguments passed after "--": frames_dir, samples, engine, frame_step,
#                               cam_eye, cam_target, cam_fov, resolution
BLENDER_RENDER_SCRIPT = r'''
import bpy
import sys
import os
import math
import json

# Parse arguments after "--"
argv = sys.argv[sys.argv.index("--") + 1:]
frames_dir = argv[0]
samples    = int(argv[1])
engine     = argv[2]
frame_step = int(argv[3])
cam_json   = argv[4]          # JSON string: {"eye":[...], "target":[...], "fov":N, "res":N} or "none"

scene = bpy.context.scene

# ── Engine ────────────────────────────────────────────────────────────
if engine.upper() == "CYCLES":
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
else:
    for name in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = name
            break
        except TypeError:
            continue
    scene.eevee.taa_render_samples = min(samples, 64)

# ── Camera override ──────────────────────────────────────────────────
if cam_json != "none":
    import mathutils
    cam = json.loads(cam_json)
    eye    = mathutils.Vector(cam["eye"])
    target = mathutils.Vector(cam["target"])
    fov    = cam["fov"]
    res    = cam.get("res", 720)

    # Find or create camera
    cam_obj = scene.camera
    if cam_obj is None:
        for o in bpy.data.objects:
            if o.type == "CAMERA":
                cam_obj = o
                break
    if cam_obj is None:
        bpy.ops.object.camera_add()
        cam_obj = bpy.context.object
        scene.camera = cam_obj

    # Look-at matrix (same math as scene_manager.set_camera)
    up = mathutils.Vector((0, 0, 1))
    forward = (target - eye).normalized()
    right = forward.cross(up).normalized()
    if right.length < 1e-6:
        right = mathutils.Vector((1, 0, 0))
    cam_up = right.cross(forward).normalized()

    rot = mathutils.Matrix((
        (right.x,   cam_up.x,  -forward.x),
        (right.y,   cam_up.y,  -forward.y),
        (right.z,   cam_up.z,  -forward.z),
    ))

    cam_obj.location = eye
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = rot.to_quaternion()

    # Remove any animation on the camera itself (in case it was keyframed)
    if cam_obj.animation_data:
        cam_obj.animation_data_clear()

    cam_obj.data.sensor_fit = "VERTICAL"
    cam_obj.data.lens_unit  = "FOV"
    cam_obj.data.angle      = math.radians(fov)
    cam_obj.data.clip_start = 0.1
    cam_obj.data.clip_end   = 20.0

    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0

    print(f"[render] Camera override: eye={list(eye)}, "
          f"target={list(target)}, fov={fov}, res={res}x{res}")

# ── Output: PNG frames ───────────────────────────────────────────────
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode  = "RGB"
scene.render.filepath = os.path.join(frames_dir, "frame_")

fps   = scene.render.fps
start = scene.frame_start
end   = scene.frame_end

scene.frame_step = frame_step
n_rendered = len(range(start, end + 1, frame_step))
output_fps = max(1, fps // frame_step)

print(f"[render] Frames {start}..{end} step={frame_step} -> "
      f"{n_rendered} frames to render")
print(f"[render] Engine={scene.render.engine}, samples={samples}")

bpy.ops.render.render(animation=True)

with open(os.path.join(frames_dir, "_meta.txt"), "w") as f:
    f.write(f"{output_fps}\n{start}\n{end}\n{frame_step}\n")

print(f"[render] Done -- {n_rendered} frames rendered")
'''


def find_blender():
    """Find the Blender binary."""
    blender = os.environ.get("BLENDER")
    if blender and os.path.isfile(blender):
        return blender
    home_blender = os.path.expanduser("~/blender/blender")
    if os.path.isfile(home_blender):
        return home_blender
    return shutil.which("blender")


def render_blend(blend_path, output_path=None, blender=None,
                 samples=16, engine="EEVEE", frame_step=3,
                 camera="thirdperson", resolution=720):
    """Render a .blend file to MP4 via PNG frames + ffmpeg.

    Args:
        frame_step:  Render every Nth frame (1=all, 3=3× faster, 6=6× faster).
        camera:      Camera preset name ("thirdperson", "topdown", "side")
                     or "original" to keep the camera saved in the .blend.
        resolution:  Output resolution (square, default 720).
    """
    import json as _json

    if blender is None:
        blender = find_blender()
    if blender is None:
        print("ERROR: Blender not found. Set BLENDER env var or --blender.")
        return False

    if shutil.which("ffmpeg") is None:
        print("ERROR: ffmpeg not found on PATH.")
        return False

    if output_path is None:
        output_path = os.path.splitext(blend_path)[0] + ".mp4"

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Build camera JSON for the Blender script
    if camera == "original":
        cam_json = "none"
        cam_label = "original (from .blend)"
    elif camera in CAMERA_PRESETS:
        preset = CAMERA_PRESETS[camera]
        cam_json = _json.dumps({
            "eye":    list(preset["eye"]),
            "target": list(preset["target"]),
            "fov":    preset["fov"],
            "res":    resolution,
        })
        cam_label = camera
    else:
        print(f"ERROR: Unknown camera preset '{camera}'. "
              f"Choose from: {', '.join(CAMERA_PRESETS)} or 'original'.")
        return False

    print(f"\n{'='*60}")
    print(f"  Rendering: {blend_path}")
    print(f"  Output:    {output_path}")
    print(f"  Engine:    {engine} ({samples} samples, step={frame_step})")
    print(f"  Camera:    {cam_label} ({resolution}x{resolution})")
    print(f"{'='*60}")

    t0 = time.time()

    with tempfile.TemporaryDirectory(prefix="blend_render_") as tmpdir:
        script_path = os.path.join(tmpdir, "_render.py")
        with open(script_path, "w") as f:
            f.write(BLENDER_RENDER_SCRIPT)

        cmd_blender = [
            blender, "--background", blend_path,
            "--python", script_path,
            "--", tmpdir, str(samples), engine, str(frame_step), cam_json,
        ]

        result = subprocess.run(cmd_blender)
        if result.returncode != 0:
            print(f"  ✗ Blender exited with code {result.returncode}")
            return False

        # Read metadata
        meta_path = os.path.join(tmpdir, "_meta.txt")
        if not os.path.exists(meta_path):
            print("  ✗ No render metadata found — Blender may have failed")
            return False

        with open(meta_path) as f:
            output_fps = int(f.readline().strip())
            start = int(f.readline().strip())
            end = int(f.readline().strip())
            step = int(f.readline().strip())

        frames = sorted(glob.glob(os.path.join(tmpdir, "frame_*.png")))
        if not frames:
            print("  ✗ No PNG frames rendered")
            return False

        print(f"  Rendered {len(frames)} PNG frames, "
              f"stitching at {output_fps}fps...")

        # ffmpeg stitch PNG → H.264 MP4
        cmd_ffmpeg = [
            "ffmpeg", "-y",
            "-framerate", str(output_fps),
            "-pattern_type", "glob",
            "-i", os.path.join(tmpdir, "frame_*.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            "-preset", "medium",
            os.path.abspath(output_path),
        ]

        result = subprocess.run(cmd_ffmpeg, capture_output=True)
        if result.returncode != 0:
            print(f"  ✗ ffmpeg failed: {result.stderr.decode()[-500:]}")
            return False

    elapsed = time.time() - t0
    size_mb = os.path.getsize(output_path) / 1e6 if os.path.exists(output_path) else 0
    print(f"  ✓ Done in {elapsed:.1f}s ({size_mb:.1f} MB, "
          f"{len(frames)} frames @ {output_fps}fps)")
    return True


def main():
    presets = list(CAMERA_PRESETS.keys()) + ["original"]
    parser = argparse.ArgumentParser(
        description="Render .blend animation files to MP4 "
                    "(Blender PNG frames → ffmpeg H.264)")
    parser.add_argument("paths", nargs="+",
                        help=".blend files or directories containing them")
    parser.add_argument("--blender", type=str, default=None,
                        help="Path to Blender binary")
    parser.add_argument("--samples", type=int, default=4,
                        help="EEVEE TAA samples (default: 4, good quality at "
                             "~3s/frame. Use 1 for fastest, 16 for best).")
    parser.add_argument("--engine", type=str, default="EEVEE",
                        choices=["EEVEE", "CYCLES"],
                        help="Render engine (default: EEVEE)")
    parser.add_argument("--frame_step", type=int, default=3,
                        help="Render every Nth frame (default: 3 = 10fps from "
                             "30fps source, 3× faster). Use 1 for full quality.")
    parser.add_argument("--camera", type=str, default="thirdperson",
                        choices=presets,
                        help="Camera preset (default: thirdperson). "
                             "'original' keeps the .blend's saved camera.")
    parser.add_argument("--resolution", type=int, default=720,
                        help="Output resolution in pixels, square (default: 720)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-render even if MP4 already exists")
    args = parser.parse_args()

    # Collect all .blend files
    blend_files = []
    for path in args.paths:
        if os.path.isfile(path) and path.endswith(".blend"):
            blend_files.append(path)
        elif os.path.isdir(path):
            found = sorted(glob.glob(os.path.join(path, "**/*.blend"),
                                     recursive=True))
            blend_files.extend(found)
        else:
            expanded = sorted(glob.glob(path))
            for p in expanded:
                if p.endswith(".blend"):
                    blend_files.append(p)
                elif os.path.isdir(p):
                    found = sorted(glob.glob(os.path.join(p, "**/*.blend"),
                                             recursive=True))
                    blend_files.extend(found)

    if not blend_files:
        print("No .blend files found.")
        sys.exit(1)

    print(f"Found {len(blend_files)} .blend file(s)")
    print(f"Camera: {args.camera} | Resolution: {args.resolution}x{args.resolution}")
    print()

    success = 0
    skipped = 0
    for blend_path in blend_files:
        mp4_path = os.path.splitext(blend_path)[0] + ".mp4"
        if os.path.exists(mp4_path) and not args.overwrite:
            print(f"  Skipping (MP4 exists): {blend_path}")
            skipped += 1
            continue
        if render_blend(blend_path, mp4_path, blender=args.blender,
                        samples=args.samples, engine=args.engine,
                        frame_step=args.frame_step,
                        camera=args.camera,
                        resolution=args.resolution):
            success += 1

    print(f"\n{'='*60}")
    print(f"  Rendered: {success}/{len(blend_files)}  Skipped: {skipped}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
