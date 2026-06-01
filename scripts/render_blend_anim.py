"""Render a .blend file to PNG frames using EEVEE."""
import bpy
import sys
import os

argv = sys.argv
args_after = argv[argv.index("--") + 1:] if "--" in argv else []
output_dir = args_after[0] if args_after else "/tmp/render_frames"

os.makedirs(output_dir, exist_ok=True)

scene = bpy.context.scene

print(f"Frame range: {scene.frame_start} - {scene.frame_end}")
print(f"FPS: {scene.render.fps}")
print(f"Total frames: {scene.frame_end - scene.frame_start + 1}")

# Configure render
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = 640
scene.render.resolution_y = 480
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = os.path.join(output_dir, "frame_")

print(f"Rendering to {output_dir}...")
bpy.ops.render.render(animation=True)
print("Render complete!")
