"""
ui_humanoid.py — RobotEnvUI variant for G1 Humanoid
=====================================================

Drop-in replacement for ui.py's RobotEnvUI. Uses HumanoidEnvironment
(G1 with Inspire hands) instead of the UR5 + Robotiq environment.

Does NOT modify ui.py or env.py.
"""

import time
import random
import os
import cv2
import numpy as np
from PIL import Image
from typing import *

from owg_robot.env_humanoid import HumanoidEnvironment
from owg_robot.camera import Camera
from owg_robot.objects import YcbObjects
from owg.utils.config import load_config
from owg.utils.grasp import Grasp2D

import pybullet as p

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "third_party", "grconvnet"))
from third_party.grconvnet import load_grasp_generator


class RobotEnvUIHumanoid:
    """
    Humanoid variant of RobotEnvUI. All public methods match the original
    so demo_vlm_humanoid.py can use it as a drop-in.
    """

    def __init__(self,
                 config: Union[Dict[str, Any], str],
                 spawn_dir: Optional[str] = None,
                 selected_obj_names: Optional[List[str]] = None,
                 selected_obj_folders: Optional[List[str]] = None,
                 asset_path: str = "./owg_robot/assets/unified_objects"):
        self.cfg = load_config(config) if isinstance(config, str) else config
        self.n_objects = self.cfg.n_objects
        self.seed = self.cfg.seed
        self.selected_obj_names = selected_obj_names
        self.selected_obj_folders = selected_obj_folders
        self.asset_path = asset_path

        # Init camera and humanoid environment
        print("[HumanoidUI] Initializing camera and PyBullet environment...", flush=True)
        cam_center = (self.cfg.camera.center_x, self.cfg.camera.center_y,
                      self.cfg.camera.center_z)
        cam_target = (self.cfg.camera.target_x, self.cfg.camera.target_y,
                      self.cfg.camera.target_z)
        self.img_size = (self.cfg.camera.img_size, self.cfg.camera.img_size)
        self.camera = Camera(cam_center, cam_target, self.cfg.camera.znear,
                             self.cfg.camera.zfar, self.img_size,
                             self.cfg.camera.fov)

        self.n_grasp_attempts = self.cfg.n_grasp_attempts
        self.env = HumanoidEnvironment(
            self.camera,
            vis=self.cfg.policy.vis,
            asset_root='./owg_robot/assets',
            debug=False,
            finger_length=0.04,
            n_grasp_attempts=self.cfg.n_grasp_attempts)
        print("[HumanoidUI] Environment ready.", flush=True)

        # Load objects
        print("[HumanoidUI] Loading objects...", flush=True)
        self.objects = YcbObjects(
            self.asset_path,
            mod_orn=['ChipsCan', 'MustardBottle', 'TomatoSoupCan'],
            mod_stiffness=['Strawberry'],
            seed=self.seed)
        self.objects.shuffle_objects()
        self.env.dummy_simulation_steps(10)

        # Spawn scene
        print("[HumanoidUI] Spawning scene...", flush=True)
        obs = self.spawn(self.n_objects, spawn_dir=spawn_dir)
        print("[HumanoidUI] Scene spawned.", flush=True)

        # GR-ConvNet grasp generator
        print("[HumanoidUI] Loading grasp generator...", flush=True)
        self.grasp_generator = load_grasp_generator(self.env.camera)
        print("[HumanoidUI] Setting up grasps...", flush=True)
        self.setup_grasps(obs, visualise_grasps=False)
        print("[HumanoidUI] Init complete.", flush=True)

        self.n_action_attempts = self.cfg.n_action_attempts
        self.n_grasp_attempts = self.cfg.n_grasp_attempts

    def spawn(self, n_objects, spawn_dir=None):
        self.n_objects = n_objects

        if self.seed is not None:
            random.seed(int(self.seed))
            np.random.seed(int(self.seed))

        video_path = None
        if spawn_dir is not None:
            os.makedirs(spawn_dir, exist_ok=True)
            video_path = os.path.join(spawn_dir, "spawn.mp4")
            self.env.camera.start_recording(video_path)

        try:
            if self.selected_obj_names is not None:
                spawn_names = list(self.selected_obj_names)[:self.n_objects]
            else:
                spawn_names = self.objects.obj_names[:self.n_objects]

            # Resolve folders
            if self.selected_obj_folders is not None:
                spawn_folders = list(self.selected_obj_folders)[:self.n_objects]
            else:
                spawn_folders = spawn_names  # For legacy, name == folder

            print(f"[spawn] Spawning {len(spawn_names)} objects", flush=True)
            for i, (obj_name, obj_folder) in enumerate(zip(spawn_names, spawn_folders)):
                path = os.path.join(self.asset_path, obj_folder, "model.urdf")
                if not os.path.exists(path):
                    path, mod_orn, mod_stiffness = self.objects.get_obj_info(obj_name)
                else:
                    mod_orn = False
                    mod_stiffness = False
                self.env.load_isolated_obj(path, obj_name, mod_orn, mod_stiffness)
                self.env.dummy_simulation_steps(30)

                if spawn_dir is not None:
                    rgb, _, _ = self.env.camera.get_cam_img()
                    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in obj_name)
                    img_path = os.path.join(spawn_dir, f"spawn_{i:03d}_{safe_name}.png")
                    cv2.imwrite(img_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

            self.init_obj_state = self.env.get_obj_states()
            obs = self.env.get_obs()
            self.env.remove_out_of_bounds_objs(width=0.8)
            return obs
        finally:
            if spawn_dir is not None:
                self.env.camera.stop_recording()

    def reset_same(self):
        assert self.init_obj_state is not None
        self.env.reset_robot()
        self.env.set_obj_state(self.init_obj_state)
        self.env.dummy_simulation_steps(10)
        obs = self.update()
        self.init_obj_state = self.env.get_obj_states()
        for _ in range(30):
            self.env.step_simulation()
        return obs

    def reset(self, new=False):
        if new:
            self.env.remove_all_obj()
            for _ in range(30):
                self.env.step_simulation()
            self.objects.set_seed(self.seed)
            self.objects.shuffle_objects()
            self.env.dummy_simulation_steps(10)
            return self.spawn(self.n_objects)
        return self.reset_same()

    def update(self):
        self.env.dummy_simulation_steps(10)
        self.env.update_obj_states()
        obs = self.env.get_obs()
        self.setup_grasps(obs)
        self.env.dummy_simulation_steps(10)
        return obs

    def setup_grasps(self, obs, visualise_grasps=False):
        """Run GR-ConvNet grasp inference (identical to ui.py)."""
        rgb, depth, seg = obs["image"], obs["depth"], obs["seg"]
        img_size = self.grasp_generator.IMG_WIDTH
        pointcloud_cam = self.env.camera.get_pointcloud()

        if img_size != self.env.camera.width:
            rgb = cv2.resize(rgb, (img_size, img_size))
            depth = cv2.resize(depth, (img_size, img_size))
            pointcloud_cam = cv2.resize(pointcloud_cam, (img_size, img_size),
                                        interpolation=cv2.INTER_LINEAR)

        for obj_id in self.env.obj_ids:
            mask = seg == obj_id
            if img_size != self.env.camera.width:
                mask = np.array(
                    Image.fromarray(mask).resize((img_size, img_size),
                                                 Image.LANCZOS))
            grasps, grasp_rects = self.grasp_generator.predict_grasp_from_mask_3d(
                rgb, depth, mask, pointcloud_cam,
                n_grasps=self.n_grasp_attempts, show_output=False)
            if img_size != self.env.camera.width:
                for j, gr in enumerate(grasp_rects):
                    grasp_rects[j][0] = int(gr[0] / img_size * self.env.camera.width)
                    grasp_rects[j][1] = int(gr[1] / img_size * self.env.camera.width)
                    grasp_rects[j][4] = int(gr[4] / img_size * self.env.camera.width)
                    grasp_rects[j][3] = int(gr[3] / img_size * self.env.camera.width)
            grasp_rects = [
                Grasp2D.from_vector(
                    x=g[1], y=g[0], w=g[4], h=g[3], theta=g[2],
                    W=self.env.camera.width, H=self.env.camera.width,
                    normalized=False, line_offset=5,
                ) for g in grasp_rects
            ]
            self.env.set_obj_grasps(obj_id, grasps, grasp_rects)

    def step(self, action):
        if action["action"] == "remove":
            success_grasp, success_target = self.env.put_obj_in_free_space(
                action["input"], grasp_indices=action["grasps"])
        elif action["action"] == "pick":
            success_grasp, success_target = self.env.put_obj_in_tray(
                action["input"], grasp_indices=action["grasps"])
        for _ in range(30):
            self.env.step_simulation()

        if not success_grasp or not success_target:
            return False, False
        elif action["input"] != action["target_id"]:
            return True, False
        else:
            return True, True

    def close(self):
        self.env.camera.stop_recording()
        self.env.camera.disable_blender_rendering()
        try:
            p.disconnect()
        except:
            pass

    # ── Occlusion helpers (same as ui.py) ──

    def set_objects_alpha(self, obj_ids, alpha):
        restore = {}
        for oid in obj_ids:
            vs = p.getVisualShapeData(oid)
            restore[oid] = []
            for entry in vs:
                link_idx = entry[1]
                rgba = entry[7]
                restore[oid].append((link_idx, rgba))
                p.changeVisualShape(oid, link_idx, rgbaColor=(rgba[0], rgba[1], rgba[2], alpha))
        return restore

    def restore_objects_rgba(self, restore_dict):
        for oid, entries in restore_dict.items():
            for link_idx, rgba in entries:
                p.changeVisualShape(oid, link_idx, rgbaColor=rgba)

    def pick_most_occluded_target(self):
        obs = self.env.get_obs()
        seg_vis = obs["seg"]
        obj_ids = list(self.env.obj_ids)
        if not obj_ids:
            raise RuntimeError("No objects in scene.")

        visible_area = {oid: int(np.count_nonzero(seg_vis == oid)) for oid in obj_ids}
        restore_all = self.set_objects_alpha(obj_ids, alpha=0.0)

        full_area = {}
        occlusion = {}
        try:
            for oid in obj_ids:
                self.set_objects_alpha([oid], alpha=1.0)
                obs_single = self.env.get_obs()
                full = int(np.count_nonzero(obs_single["seg"] == oid))
                self.set_objects_alpha([oid], alpha=0.0)
                full_area[oid] = full
                occlusion[oid] = 1.0 - (visible_area[oid] / float(full)) if full > 0 else 0.0
        finally:
            self.restore_objects_rgba(restore_all)

        best_id = max(obj_ids, key=lambda oid: (occlusion[oid], -visible_area[oid]))
        target_name = self.env.obj_names[self.env.obj_ids.index(best_id)]
        id_to_name = {int(oid): str(self.env.obj_names[self.env.obj_ids.index(oid)]) for oid in obj_ids}

        return target_name, {
            "best_id": int(best_id),
            "best_name": str(target_name),
            "id_to_name": id_to_name,
            "visible_area": {int(k): int(v) for k, v in visible_area.items()},
            "full_area": {int(k): int(v) for k, v in full_area.items()},
            "occlusion": {int(k): float(v) for k, v in occlusion.items()},
        }
