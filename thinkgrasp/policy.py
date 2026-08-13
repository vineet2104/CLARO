import os
import cv2
import base64
import logging
import numpy as np
import torch
import open3d as o3d
from PIL import Image
import ray
from openai import OpenAI
import matplotlib
matplotlib.use('Agg') # Force non-interactive, thread-safe rendering
import matplotlib.pyplot as plt
import pybullet as p

import fcntl
import tempfile

# ThinkGrasp imports
import thinkgrasp.thinkgrasp_utils as utils
from owg.markers.postprocessing import masks_to_marks
from owg.markers.visualizer import load_mark_visualizer
from owg.utils.pointcloud import get_global_renderer, ReusableO3DViewer, render_o3d_image
from owg.utils.config import load_config


class ThinkGraspPolicy:
    """
    Implements the ThinkGrasp pipeline: LLM Reasoning -> LangSAM Grounding -> 
    Point Cloud Cropping -> GraspNet 6DoF Generation.
    """
    def __init__(self, config_path: str, verbose: bool = False, vis: bool = False, use_grasp_ranker: bool = True, langsam_model=None, graspnet_model=None, model_name: str = "gpt-5.4"):
        self.vis = vis
        self.verbose = verbose
        self.config_path = config_path
        self.model_name = model_name

        # Initialize OpenAI (only needed for direct OpenAI models)
        self._use_openai_direct = not any(
            model_name.startswith(p) for p in
            ("gcp/", "azure/", "aws/", "nvidia/", "openai/", "gemini", "grok-", "qwen/")
        )
        if self._use_openai_direct:
            self.api_key = os.environ.get("OPENAI_API_KEY")
            if not self.api_key:
                logging.warning("OPENAI_API_KEY not found in environment variables.")
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None

        # Initialize the shared GraspNet model
        self.graspnet = graspnet_model
        if self.graspnet is None:
            logging.error("GraspNet model was not provided to the policy!")

        # Initialize the shared LangSAM model
        self.langsam_actor = langsam_model
        if self.langsam_actor is None:
            logging.error("LangSAM model was not provided to the policy!")

        # # Initialize persistent Open3D renderer
        # if self.vis:
        #     self.o3d_renderer = get_global_renderer(width=1024, height=1024)
        #     # self.interactive_viewer = ReusableO3DViewer(width=960, height=720, visible=True)
        
        # Define patch size for distance filtering
        self.patch_size = 32 

    def predict(self, obs: dict, user_query: str, grasps=None, save_cropping_path: str=None, save_grounding_path: str = None, save_grasp_path: str = None):
        color_image = obs['image']
        depth_image = obs['depth']
        mask_image = obs['seg']

        # 1. Image encoding for LLM
        image_pil = Image.fromarray(color_image)
        _, buffer = cv2.imencode('.png', cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR))
        base64_image = base64.b64encode(buffer).decode('utf-8')

        # 2. LLM Reasoning
        result = {
                    "selected_object": None,
                    "cropping_box": None,
                    "objects": []
                }
        _thinkgrasp_system_prompt = (
            "Given a 1024x1024 input image and the provided instruction, perform the following steps:\n"
            "Target Object Selection:\n"
            "Identify the object in the image that best matches the instruction. If the target object is found, select it as the target object.\n"
            "If the target object is not visible, select the most cost-effective object or object part considering ease of grasping, importance, and safety.\n"
            "If the object has a handle or a part that is easier or safer to grasp, strongly prefer to select that part.\n"
            "Consider the geometric shape of the objects and the gripper's success rate when selecting the target object or object part.\n"
            "Output the name of the selected object or object part as [object:color and name] or [object part:color and name]..\n"
            "Round object means like ball. Cup is different from mug."
            "Cropping Box Calculation:\n"
            "Calculate a cropping box that includes the target object and all surrounding objects that might be relevant for grasping.\n"
            "Provide the coordinates of the cropping box in the format (top-left x, top-left y, bottom-right x, bottom-right y).\n"
            "Object Properties within Cropping Box:\n"
            "For each object within the cropping box, provide the following properties:\n"
            "Grasping Score: Evaluate the ease or difficulty of grasping the object on a scale from 0 to 100 (0 being extremely difficult, 100 being extremely easy).\n"
            "Material Composition: Evaluate the material composition of the object on a scale from 0 to 100 (0 being extremely weak, 100 being extremely strong).\n"
            "Surface Texture: Evaluate the texture of the object's surface on a scale from 0 to 100 (0 being extremely smooth, 100 being extremely rough).\n"
            "Stability Assessment: Assess the stability of the object on a scale from 0 to 100 (0 being extremely unstable, 100 being extremely stable).\n"
            "Centroid Coordinates: Provide the coordinates (x, y) of the object's center of mass across the entire image.\n"
            "Preferred Grasping Location: Divide the cropping box into a 3x3 grid and return a number from 1 to 9 indicating the preferred grasping location (1 for top-left, 9 for bottom-right).\n"
            "Additionally, consider the preferred grasping location that is most successful for the UR5 robotic arm and gripper.\n"
            "Output should be in the following format:\n"
            "Selected Object/Object Part: [object:color and name] or [object part:color and name]\n"
            "Cropping Box Coordinates: (top-left x, top-left y, bottom-right x, bottom-right y)\n"
            "Objects and Their Properties:\n"
            "Object: [color and name]\n"
            "Grasping Score: [value]\n"
            "Material Composition: [value]\n"
            "Surface Texture: [value]\n"
            "Stability Assessment: [value]\n"
            "Centroid Coordinates: (x, y)\n"
            "Preferred Grasping Location: [value]\n"
            "...\n"
            "Example Output:\n"
            "Selected Object/Object Part: [object:blue ball]\n"
            "Cropping Box Coordinates: (50, 50, 200, 200)\n"
            "Objects and Their Properties:\n"
            "Object: Blue Ball\n"
            "Grasping Score: 90\n"
            "Material Composition: 80\n"
            "Surface Texture: 20\n"
            "Stability Assessment: 95\n"
            "Centroid Coordinates: (125, 125)\n"
            "Preferred Grasping Location: 5\n"
            "Object: Yellow Bottle\n"
            "Grasping Score: 75\n"
            "Material Composition: 70\n"
            "Surface Texture: 30\n"
            "Stability Assessment: 80\n"
            "Centroid Coordinates: (100, 150)\n"
            "Preferred Grasping Location: 3\n"
            "Object: Black and Blue Scissors\n"
            "Grasping Score: 60\n"
            "Material Composition: 85\n"
            "Surface Texture: 40\n"
            "Stability Assessment: 70\n"
            "Centroid Coordinates: (175, 175)\n"
            "Preferred Grasping Location: 7"
        )

        try:
            if not self._use_openai_direct:
                # Route through project's unified model router (Gemini, NVIDIA, etc.)
                from models import call_model
                output = call_model(
                    images=[image_np],
                    prompt=user_query,
                    system_prompt=_thinkgrasp_system_prompt,
                    model_name=self.model_name,
                    temp=0.0,
                    n_tokens=713,
                )
                print("Requested model:", self.model_name)
            else:
                # Original OpenAI direct path
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": _thinkgrasp_system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_query},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                            ]
                        }
                    ],
                    temperature=0,
                    max_completion_tokens=713,
                    top_p=1,
                    frequency_penalty=0,
                    presence_penalty=0
                )
                output = response.choices[0].message.content
                print("Requested model:", response.model)

            result = self.process_grasping_result(output)
            print("GPT response:")
            print(output)
            print()

        except Exception as e:
            logging.error(f"Error with VLM API request: {e}")

        # Fallback target selection
        if not result['selected_object']:
            fallback_object = self.select_fallback_object(result['objects'])
            if fallback_object:
                goal = fallback_object['name']
                print(f"Target not visible/selected. Falling back to highest-scored object: '{goal}'")
            else:
                goal = user_query
                print(f"No objects available for fallback. Defaulting to raw user query: '{goal}'")
        else:
            goal = result['selected_object']

        preferred_grasping_location = 5     # Default to center if not specified
        for obj in result['objects']:
            if obj['name'] == goal:
                preferred_grasping_location = obj.get('preferred_grasping_location', 5)

        # 3. LangSAM Grounding
        masks, boxes, phrases, logits = ray.get(self.langsam_actor.predict.remote(image_pil, goal))
        if masks is None or masks.numel() == 0:
            masks, boxes, phrases, logits = ray.get(self.langsam_actor.predict.remote(image_pil, user_query))
            if masks is None or masks.numel() == 0:
                masks, boxes, phrases, logits = ray.get(self.langsam_actor.predict.remote(image_pil, "object"))

        # Visualize grounding
        if self.vis:
            marked_image_grounding = self.visualize_grounding(color_image, masks, phrases)
            if save_grounding_path is not None:
                os.makedirs(os.path.dirname(save_grounding_path), exist_ok=True)
                Image.fromarray(marked_image_grounding).save(save_grounding_path)

        boxes_list = boxes.cpu().numpy().tolist()
        cropping_box = self.create_cropping_box_from_boxes(boxes_list, (color_image.shape[1], color_image.shape[0]), margin=40) # TODO: abalation on margin

        # Visualize cropping
        if self.vis:
            self.visualize_cropping_box(color_image, cropping_box, save_path=save_cropping_path)

        bbox_images, bbox_positions = self.get_bbox_data_from_perspective(
            boxes_list, color_image, obs['points'], preferred_grasping_location
        )

        # 4. Point Cloud Cropping
        # if 'points' not in obs:
        #     print("Point cloud data missing from observation.")
        #     return {'action': 'fail', 'reason': 'Point cloud data missing from observation.'}
        
        # Build the full scene point cloud and the cropped point cloud
        pcd, cropped_pcd = self.crop_pointcloud(cropping_box, color_image, obs['points'])

        # # Visualize the cropped point cloud
        # o3d.visualization.draw_geometries([pcd], window_name="Full Point Cloud")
        # o3d.visualization.draw_geometries([ cropped_pcd], window_name="Cropped Point Cloud")
                    
        # 5. GraspNet
        if cropped_pcd is None or len(np.asarray(cropped_pcd.points)) == 0:
            print("Cropped point cloud is empty.")
            return {'action': 'fail', 'reason': 'Cropped point cloud is empty.'}

        active_pcd = cropped_pcd 

        with torch.no_grad():
            grasp_pose_set, _, remain_gg = self.graspnet.grasp_detection(active_pcd, None)
        print("Number of grasping poses", len(grasp_pose_set))

        if len(grasp_pose_set) == 0:
            # Fallback to full point cloud
            print("Fallback triggered: Using full point cloud for GraspNet.")
            active_pcd = pcd
            
            with torch.no_grad():
                grasp_pose_set, _, remain_gg = self.graspnet.grasp_detection(active_pcd, None)
                print("Number of grasping poses", len(grasp_pose_set))
            if len(grasp_pose_set) == 0:
                print(f'Object {goal} has empty grasp candidate list.')
                return {'action': 'fail', 'reason': f'Object {goal} has empty grasp candidate list.'}

        # 6. Action Selection Phase
        remain_bbox_images, bboxes, pos_bboxes, grasps_tensor = utils.preprocess(
            bbox_images, bbox_positions, grasp_pose_set, (self.patch_size, self.patch_size)
        )
        
        if bboxes is None:
            print("BBoxes missing after preprocessing.")
            return {'action': 'fail', 'reason': 'BBoxes missing after preprocessing.'}
        
        if len(grasp_pose_set) == 1:
            action_indices = [0]
        else:
            with torch.no_grad():
                action_indices = self.rank_actions(bboxes, pos_bboxes, user_query, grasps_tensor)
        
        selected_action = grasp_pose_set[action_indices[0]]
        selected_actions = [grasp_pose_set[i] for i in action_indices]

        # Visualize top-ranked grasp
        if self.vis and save_grasp_path is not None:
            self.visualize_grasps(
                pcd=active_pcd,
                all_grasp_geometries=remain_gg,
                save_path=save_grasp_path,
                preferred_points=bbox_positions,
                ranked_indices=action_indices,
            )

            root, ext = os.path.splitext(save_grasp_path)
            save_grasp_top_down_path = f"{root}_top_down{ext or '.png'}"

            self.visualize_grasps_top_down(
                pcd=active_pcd,
                all_grasp_geometries=remain_gg,
                save_path=save_grasp_top_down_path,
                preferred_points=bbox_positions,
                ranked_indices=action_indices,
            )

        # Include first LangSAM mask for grounding accuracy measurement
        _langsam_mask_np = masks[0].cpu().numpy() if masks is not None and masks.numel() > 0 else None

        return {
            'action': 'pick',
            'input': user_query,
            'pose': selected_action,      # keep backward compatibility
            'poses': selected_actions,    # ranked grasp candidates
            'chosen_target': goal,
            'langsam_mask': _langsam_mask_np,  # for grounding SR measurement
        }

    # Helper Methods
    def rank_actions(self, bboxes, pos_bboxes, text, actions, evaluate=True):
        distances = torch.sqrt((actions[0, :, 0] - pos_bboxes[0, 0, 0]) ** 2 +
                            (actions[0, :, 1] - pos_bboxes[0, 0, 1]) ** 2)

        # Keep only the 10 closest grasps or all grasps if fewer than 10 exist.
        num_distances_to_select = min(10, distances.numel())

        top_dist_indices = torch.topk(
            distances,
            k=num_distances_to_select,
            largest=False
        ).indices

        return [int(i.item()) for i in top_dist_indices]

    def select_action(self, bboxes, pos_bboxes, text, actions, evaluate=True):
        # Find the indices and values of the smallest distances
        top_dist_indices = self.rank_actions(
            bboxes, pos_bboxes, text, actions, evaluate=evaluate
        )
        
        # Select the action with the smallest distance among the top distances
        min_dist_index = top_dist_indices[0]

        return min_dist_index.item()

    def process_grasping_result(self, output: str):
        lines = output.strip().split('\n')
        result = {
            "action": None,
            "selected_object": None,
            "cropping_box": None,
            "objects": [],
            "is_part": False
        }

        for i, line in enumerate(lines):
            if line.startswith("Action:"):
                result["action"] = line.split(":", 1)[1].strip().lower()
            elif line.startswith("Selected Object/Object Part:"):
                selected_object = line.split(": ", 1)[1].strip()
                if selected_object.startswith("[object part:"):
                    result["is_part"] = True
                    selected_object = selected_object[len("[object part:"):].strip(" ]")
                else:
                    result["is_part"] = False
                    selected_object = selected_object[len("[object:"):].strip(" ]")
                result["selected_object"] = selected_object
            
            elif line.startswith("Cropping Box Coordinates:"):
                coords = line.split(": ")[1].strip()[1:-1]
                result["cropping_box"] = tuple(map(int, coords.split(", ")))
            elif line.startswith("Object:"):
                obj = {
                    "name": line.split(": ")[1].strip(),
                    "grasping_score": int(lines[i + 1].split(": ")[1].strip()),
                    "material_composition": int(lines[i + 2].split(": ")[1].strip()),
                    "surface_texture": int(lines[i + 3].split(": ")[1].strip()),
                    "stability_assessment": int(lines[i + 4].split(": ")[1].strip()),
                    "centroid_coordinates": tuple(map(int, lines[i + 5].split(": ")[1].strip()[1:-1].split(", "))),
                    "preferred_grasping_location": int(lines[i + 6].split(": ")[1].strip())
                }
                result["objects"].append(obj)

        return result
    
    def select_fallback_object(self, objects):
        # Select the most cost-effective object to move
        sorted_objects = sorted(objects, key=lambda x: x['grasping_score'], reverse=True)
        return sorted_objects[0] if sorted_objects else None

    def create_cropping_box_from_boxes(self, boxes, image_size, margin=20):
        if not boxes:
            # If boxes list is empty, return a default cropping box (e.g., full image)
            return 0, 0, image_size[0], image_size[1]
        
        # Create a cropping box that includes all detected bounding boxes
        x1_min, y1_min, x2_max, y2_max = float('inf'), float('inf'), float('-inf'), float('-inf')
        
        for box in boxes:
            x1, y1, x2, y2 = box
            if x1 < x1_min: x1_min = x1
            if y1 < y1_min: y1_min = y1
            if x2 > x2_max: x2_max = x2
            if y2 > y2_max: y2_max = y2
        
        # Add margin to the bounding box
        x1_min = max(0, x1_min - margin)
        y1_min = max(0, y1_min - margin)
        x2_max = min(image_size[0], x2_max + margin)
        y2_max = min(image_size[1], y2_max + margin)

        return int(x1_min), int(y1_min), int(x2_max), int(y2_max)
    
    def crop_pointcloud(self, cropping_box, color_image, obs_points):
        image_height, image_width = color_image.shape[:2]
        x1, y1, x2, y2 = map(int, cropping_box)

        x1 = max(0, min(x1, image_width - 1))
        x2 = max(0, min(x2, image_width))
        y1 = max(0, min(y1, image_height - 1))
        y2 = max(0, min(y2, image_height))

        points_3d = np.asarray(obs_points, dtype=np.float64).reshape(image_height, image_width, 3)
        colors = np.asarray(color_image, dtype=np.float64) / 255.0

        # full cloud
        full_points = points_3d.reshape(-1, 3)
        full_colors = colors.reshape(-1, 3)
        full_valid = np.isfinite(full_points).all(axis=1)

        full_pcd = o3d.geometry.PointCloud()
        full_pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(full_points[full_valid], dtype=np.float64))
        full_pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(full_colors[full_valid], dtype=np.float64))

        # cropped cloud
        crop_points = points_3d[y1:y2, x1:x2, :].reshape(-1, 3)
        crop_colors = colors[y1:y2, x1:x2, :].reshape(-1, 3)
        crop_valid = np.isfinite(crop_points).all(axis=1)

        cropped_pcd = o3d.geometry.PointCloud()
        cropped_pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(crop_points[crop_valid], dtype=np.float64))
        cropped_pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(crop_colors[crop_valid], dtype=np.float64))

        return full_pcd, cropped_pcd
    
    def get_bbox_data_from_perspective(self, boxes, color_image, obs_points, preferred_grasping_location):
        bbox_images = []
        bbox_positions = []
        
        image_height, image_width = color_image.shape[:2]
        points_3d = obs_points.reshape(image_height, image_width, 3)
        
        grid_size = 3
        grid_cells = [(i, j) for i in range(grid_size) for j in range(grid_size)]
        
        for box in boxes:
            x0, y0, x1, y1 = map(int, box)
            width = x1 - x0
            height = y1 - y0
            
            if preferred_grasping_location < 1 or preferred_grasping_location > 9:
                preferred_grasping_location = 5
                
            row, col = grid_cells[preferred_grasping_location - 1]
            cell_width = width // grid_size
            cell_height = height // grid_size
            
            cell_x0 = x0 + col * cell_width
            cell_y0 = y0 + row * cell_height
            cell_x1 = cell_x0 + cell_width
            cell_y1 = cell_y0 + cell_height
            
            bbox_image = color_image[cell_y0:cell_y1, cell_x0:cell_x1]
            bbox_images.append(bbox_image)
            
            # Extract the exact 3D coordinate of the chosen grid cell directly from the perspective point cloud
            pixel_x = (cell_x0 + cell_x1) // 2
            pixel_y = (cell_y0 + cell_y1) // 2
            
            # Ensure within bounds
            pixel_x = np.clip(pixel_x, 0, image_width - 1)
            pixel_y = np.clip(pixel_y, 0, image_height - 1)
            
            real_3d_pos = points_3d[pixel_y, pixel_x]
            bbox_positions.append(real_3d_pos.tolist())
            
        return bbox_images, bbox_positions
    
    # Visualize
    def visualize_grounding(self, image: np.ndarray, masks, phrases: list) -> np.ndarray:
        """
        Visualizes the grounding output using MarkVisualizer.
        Returns the marked numpy array.
        """
        if masks is None or len(masks) == 0:
            return image.copy()

        # Convert LangSAM tensor masks to boolean numpy array (N, H, W)
        masks_np = masks.cpu().numpy().astype(bool)

        # Process markers from masks
        markers = masks_to_marks(masks_np, labels=phrases)

        # Load the full config, then pass ONLY the visualizer subset
        cfg = load_config(self.config_path)
        config_for_visualizer = cfg.grounding.visualizer
        visualizer = load_mark_visualizer(config_for_visualizer)

        # Generate and return the marked image
        marked_image = visualizer.visualize(image=image.copy(), marks=markers)
        
        return marked_image

    def visualize_cropping_box(self, image, cropping_box, save_path: str = None):
        # Visualize the cropping box on the image
        x1, y1, x2, y2 = cropping_box
        plt.figure()
        plt.imshow(image)
        plt.gca().add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, edgecolor='red', facecolor='none'))
        plt.title("Cropping Box Visualization")
        
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight')
            
        plt.close()

    def visualize_grasps_3D(self, pcd, grasp_geometries, num_grasps):
        logging.info(f"Visualizing {num_grasps} grasps. DRAG to rotate, SPACE to advance.")
        
        origin_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        geometries_to_render = [pcd, origin_frame] + grasp_geometries
        
        # 1. Update the geometries
        self.interactive_viewer.show(geometries_to_render)
        
        # 2. Keep the window interactive until you hit Spacebar
        self.interactive_viewer.spin()

    def visualize_grasps(
        self,
        pcd,
        all_grasp_geometries,
        save_path: str = None,
        preferred_points=None,
        ranked_indices=None,
        front=None,
        up=None,
        zoom: float = 0.25,
    ) -> np.ndarray:
        if not self.vis or not all_grasp_geometries:
            return None

        logging.info(
            f"Rendering {len(all_grasp_geometries)} grasps "
            f"(best=red, second=blue, rest=gray, ranking point=green)..."
        )

        origin_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.1,
            origin=[0, 0, 0]
        )
        geometries_to_render = [pcd, origin_frame]

        n = len(all_grasp_geometries)

        if ranked_indices is not None and len(ranked_indices) > 0:
            best_idx = int(ranked_indices[0])
        else:
            best_idx = 0

        if ranked_indices is not None and len(ranked_indices) > 1:
            second_idx = int(ranked_indices[1])
        else:
            second_idx = None

        best_idx = max(0, min(best_idx, n - 1))
        if second_idx is not None:
            second_idx = max(0, min(second_idx, n - 1))

        lookat = all_grasp_geometries[best_idx].get_center().tolist()

        for i, geom in enumerate(all_grasp_geometries):
            if i == best_idx:
                geom.paint_uniform_color([1.0, 0.0, 0.0])   # best ranked grasp: red
            elif second_idx is not None and i == second_idx:
                geom.paint_uniform_color([0.0, 0.0, 1.0])   # second ranked grasp: blue
            else:
                geom.paint_uniform_color([0.5, 0.5, 0.5])   # rest: gray

            geometries_to_render.append(geom)

        # Visualize only the ranking point = first bbox position
        if preferred_points is not None and len(preferred_points) > 0:
            pt = np.asarray(preferred_points[0], dtype=np.float64).reshape(-1)
            if pt.shape[0] >= 3 and np.all(np.isfinite(pt[:3])):
                marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.010)
                marker.translate(pt[:3])
                marker.paint_uniform_color([0.0, 1.0, 0.0])  # green
                geometries_to_render.append(marker)

        if front is None:
            front = [0, 1, 1]
        if up is None:
            up = [0, 0, 1]

        rendered_2d_image = None

        # Serialize Open3D rendering across parallel workers
        lock_path = os.path.join(tempfile.gettempdir(), "claro_open3d_render.lock")
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                rendered_2d_image = render_o3d_image(
                    geometry_list=geometries_to_render,
                    lookat=lookat,
                    front=front,
                    up=up,
                    zoom=zoom,
                    width=1024,
                    height=1024,
                    background_color=(1, 1, 1),
                )
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)

        if save_path is not None and rendered_2d_image is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            from PIL import Image
            Image.fromarray(rendered_2d_image).save(save_path)

        return rendered_2d_image
    

    def visualize_grasps_top_down(
        self,
        pcd,
        all_grasp_geometries,
        save_path: str = None,
        preferred_points=None,
        ranked_indices=None,
    ) -> np.ndarray:
        return self.visualize_grasps(
            pcd=pcd,
            all_grasp_geometries=all_grasp_geometries,
            save_path=save_path,
            preferred_points=preferred_points,
            ranked_indices=ranked_indices,
            front=[0, 0, 1],
            up=[0, 1, 0],
            zoom=0.25,
        )