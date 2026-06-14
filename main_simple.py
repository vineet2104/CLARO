from graspmas.graspmas import GraspMAS
from argparse import ArgumentParser
import asyncio
import os
import cv2
import numpy as np

def parse():
    args = ArgumentParser()
    args.add_argument("--api-file", type=str, default="api.key")
    args.add_argument("--query", type=str, required=True)
    args.add_argument("--image-path", type=str, required=True)
    args.add_argument("--max-round", type=int, default=5)
    args.add_argument("--save-folder", type=str, default="graspmas_test")
    args.add_argument("--step-idx", type=int, default=0)
    return args.parse_args()

if __name__ == "__main__":
    print("Start!")
    args = parse()

    os.makedirs(args.save_folder, exist_ok=True)

    img = cv2.imread(args.image_path)
    H, W = img.shape[:2]

    fake_depth = np.full((H, W), 1234.5, dtype=np.float32)

    graspmas = GraspMAS(
        api_file=args.api_file,
        max_round=args.max_round,
    )

    save_path, grasp_pose = asyncio.run(
        graspmas.query(
            query=args.query,
            image=args.image_path,
            depth=fake_depth,
            save_folder=args.save_folder,
            step_idx=args.step_idx,
        )
    )

    print("Grasp pose:", grasp_pose)
    print("End!")