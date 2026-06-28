#!/usr/bin/env python3
"""Quick test that GroundedSAM loads and can segment."""
import sys
sys.path.insert(0, '/data/vineet/CLARO-Robot')

import numpy as np

print("Testing GroundedSAM loading...")
from unograsp.grounded_sam import GroundedSAM

gsam = GroundedSAM()

# Create a dummy image (red square on white background)
img = np.ones((480, 640, 3), dtype=np.uint8) * 255
img[100:200, 200:400] = [255, 0, 0]  # red rectangle

result = gsam.segment(img, "red rectangle")
print(f"Detections: {len(result['masks'])} masks")
if result['masks']:
    print(f"  Best mask area: {result['masks'][0].sum()} pixels")
    print(f"  Score: {result['scores'][0]:.3f}")
    print(f"  Phrase: {result['phrases'][0]}")
else:
    print("  (No detections — expected for synthetic test image)")

print("\n✓ GroundedSAM loaded successfully!")
