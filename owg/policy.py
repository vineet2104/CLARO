from typing import List, Dict, Any, Optional
from owg.visual_prompt import VisualPrompterPlanning, VisualPrompterGrounding, VisualPrompterGraspRanking
from owg.utils.image import display_image
from owg.utils.grasp import Grasp2D
from owg.utils.pointcloud import to_o3d
import numpy as np
from PIL import Image
import os


class OwgPolicy:
    """
    Implement OWG algorithm to predict next gripper action given user query and observation
    """

    def __init__(self,
                 config_path: str,
                 verbose: bool = False,
                 vis: bool = False,
                 use_grasp_ranker: bool = True):
        self.vis = vis
        self.grounder = VisualPrompterGrounding(config_path, debug=verbose)
        self.planner = VisualPrompterPlanning(config_path, debug=verbose)
        if use_grasp_ranker:
            self.grasp_ranker = VisualPrompterGraspRanking(config_path,
                                                           debug=verbose)
        self.use_grasp_ranker = use_grasp_ranker

    def predict(self,
                obs: Dict[str, Any],
                user_query: str,
                grasps: Optional[Dict[int, Any]] = None,
                save_grounding_path: Optional[str] = None,
                save_grasp_path: Optional[str] = None):
        image = obs["image"]
        all_masks = np.asarray(obs["sam_masks"], dtype=bool)
        # SAM marker IDs: 1, 2, ..., N
        marker_ids = np.arange(1, len(all_masks) + 1, dtype=np.int32)
        marker_data = {"masks": all_masks, "labels": marker_ids,}

        # grounding
        if self.vis:
            visual_prompt, _ = self.grounder.prepare_image_prompt(
                image.copy(), marker_data)
            marked_image_grounding = visual_prompt[-1]
            if save_grounding_path is not None:
                os.makedirs(os.path.dirname(save_grounding_path), exist_ok=True)
                Image.fromarray(marked_image_grounding).save(save_grounding_path)

        dets, target_mask, target_ids = self.grounder.request(text_query=user_query,
                                                    image=image.copy(),
                                                    data=marker_data)

        try:
            target_id = int(target_ids[0])   # assume single correct object
        except (IndexError, TypeError, ValueError):
            print(f"Object not found: {user_query}")
            return {
                "action": "fail",
                "reason": f"Target object not found: {user_query}.",
            }

        # planning
        plan = self.planner.request(text_query=target_id,
                            image=image.copy(),
                            data=marker_data)
        action = plan[0]
        action["target_id"] = target_id

        # Sungsu change: catch failure cases.
        try:
            input_id = int(action["input"])   # SAM marker ID
            obj_grasps = grasps[input_id]
        except (KeyError, TypeError, ValueError):
            print(f"Marker {action.get('input')} has no grasp candidate list.")
            return {
                "action": "fail",
                "reason": f"Marker {action.get('input')} has no grasp candidate list.",
            }

        if obj_grasps is None or len(obj_grasps) == 0:
            print(f"Marker {input_id} has empty grasp candidate list.")
            return {
                "action": "fail",
                "reason": f"Marker {input_id} has empty grasp candidate list.",
            }
        action["grasps"] = list(range(len(obj_grasps)))

        # Pick the right SAM mask for grasp ranking.
        if action['action'] == 'pick':
            obj_mask = target_mask
        else:
            try:
                obj_mask = all_masks[marker_ids.tolist().index(input_id)]
            except ValueError:
                print(f'Marker {input_id} not detected in current SAM masks '
                    f'(marker_ids={marker_ids.tolist()})')
                return {
                    'action': 'fail',
                    'reason': f'Marker {input_id} not detected in current SAM masks.'
                }
    
        # grasp ranking
        if self.use_grasp_ranker:

            if not self.grasp_ranker.use_3d_prompt:
                req_data = {"grasps": obj_grasps, "mask": obj_mask}
                inp_prompt = image.copy()

            else:
                points = obs["points"]
                colors = image.reshape(-1, 3) / 255.0
                cloud = to_o3d(points, colors)
                req_data = {
                    "grasps": obj_grasps,
                }
                inp_prompt = cloud

            if self.vis:
                # Visualize grounding visual prompt
                visual_prompt, _ = self.grasp_ranker.prepare_image_prompt(
                    inp_prompt, req_data)
                marked_image_grasping = visual_prompt[-1]
                if save_grasp_path is not None:
                    os.makedirs(os.path.dirname(save_grasp_path), exist_ok=True)
                    Image.fromarray(marked_image_grasping).save(save_grasp_path)

            # _, _, grasp_indices = self.grasp_ranker.request(
            #     inp_prompt, req_data)

            # action['grasps'] = grasp_indices

            # fall back
            resp = self.grasp_ranker.request(inp_prompt, req_data)

            if (not resp) or (not isinstance(resp, (list, tuple))) or (len(resp) < 3) or (resp[2] is None) or (len(resp[2]) == 0):
                # keep default order (no re-ranking)
                # action['grasps'] is already set below / earlier
                print("[warn] grasp_ranker returned empty; using default grasp order")
            else:
                grasp_indices = resp[2]
                action['grasps'] = grasp_indices

        return action

    # def predict(self,
    #             obs: Dict[str, Any],
    #             user_query: str,
    #             grasps: Optional[List[tuple]] = None,
    #             save_grounding_path: Optional[str] = None,
    #             save_grasp_path: Optional[str] = None):
    #     image, seg = obs['image'], obs['seg']
    #     # per object mask and Grasp2D objects
    #     obj_ids = np.unique(seg)[1:]
    #     all_masks = np.stack([seg == objID for objID in obj_ids])
    #     marker_data = {'masks': all_masks, 'labels': obj_ids}

    #     print("\n[policy-debug] after obj_mask creation")
    #     print("[policy-debug] image.shape:", image.shape)
    #     print("[policy-debug] obj_mask.shape:", all_masks.shape)
    #     print("[policy-debug] obj_mask dtype:", all_masks.dtype)

    #     # grounding
    #     if self.vis:
    #         # Visualize grounding visual prompt
    #         visual_promppt, _ = self.grounder.prepare_image_prompt(
    #             image.copy(), marker_data)
    #         marked_image_grounding = visual_promppt[-1]
    #         if save_grounding_path is not None:
    #             os.makedirs(os.path.dirname(save_grounding_path), exist_ok=True)
    #             Image.fromarray(marked_image_grounding).save(save_grounding_path)

    #     dets, target_mask, target_ids = self.grounder.request(text_query=user_query,
    #                                                 image=image.copy(),
    #                                                 data=marker_data)
    #     try:
    #         target_mask_index = list(dets.keys())[0]
    #         target_id = target_ids[0]  # assume single correct object
    #     except IndexError:
    #         print(f'Object not found: {user_query}')
    #         return {'action': 'fail', 'reason': f'Target object not found: {user_query}.'}

    #     # planning
    #     plan = self.planner.request(text_query=target_id,
    #                                 image=image.copy(),
    #                                 data=marker_data)
    #     action = plan[0]
    #     action['target_id'] = target_id

    #     # Sungsu change: catch failure cases.
    #     try:
    #         obj_grasps = grasps[action['input']]
    #     except (KeyError, IndexError):
    #         print(f'Object {action["input"]} not detected in image.')
    #         return {'action': 'fail', 'reason': f'Object {action["input"]} not detected in image.'}

    #     if obj_grasps is None or len(obj_grasps) == 0:
    #         print(f'Object {action["input"]} has empty grasp candidate list.')
    #         return {'action': 'fail', 'reason': f'Object {action["input"]} has empty grasp candidate list.'}
    #     action['grasps'] = list(range(len(grasps[action['input']])))

    #     # pick the right mask for ranking
    #     if action['action'] == 'pick':
    #         obj_mask = target_mask
    #     else:
    #         try:
    #             obj_mask = all_masks[obj_ids.tolist().index(action['input'])]
    #         except ValueError:
    #             print(f'Object {action["input"]} not detected in current seg masks (obj_ids={obj_ids.tolist()})')
    #             return {'action': 'fail', 'reason': f'Object {action["input"]} not detected in current seg masks (obj_ids={obj_ids.tolist()})'}

    #     # grasp ranking
    #     if self.use_grasp_ranker:

    #         if not self.grasp_ranker.use_3d_prompt:
    #             req_data = {'grasps': obj_grasps, 'mask': obj_mask}
    #             inp_prompt = image.copy()

    #         else:
    #             points = obs['points']
    #             colors = image.reshape(-1, 3) / 255.
    #             cloud = to_o3d(points, colors)
    #             req_data = {
    #                 'grasps': obj_grasps,
    #             }
    #             inp_prompt = cloud

    #         print("\n[policy-debug2] after obj_mask creation")
    #         print("[policy-debug2] image.shape:", image.shape)
    #         print("[policy-debug2] obj_mask.shape:", obj_mask.shape)
    #         print("[policy-debug2] obj_mask dtype:", obj_mask.dtype)
    #         print("[policy-debug2] obj_mask unique:", np.unique(obj_mask)[:20])

    #         debug_dir = "debug_grasp_ranker"
    #         os.makedirs(debug_dir, exist_ok=True)

    #         # Use something unique if this is inside a loop
    #         debug_name = "ranker_debug"
    #         import cv2

    #         # 1. Save input prompt image
    #         cv2.imwrite(
    #             os.path.join(debug_dir, f"{debug_name}_inp_prompt.png"),
    #             cv2.cvtColor(inp_prompt, cv2.COLOR_RGB2BGR)
    #         )

    #         # 2. Save raw image before copy, to confirm image == inp_prompt
    #         cv2.imwrite(
    #             os.path.join(debug_dir, f"{debug_name}_image.png"),
    #             cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    #         )

    #         # 3. Save object mask
    #         mask_u8 = (np.asarray(obj_mask).astype(np.uint8) * 255)
    #         cv2.imwrite(
    #             os.path.join(debug_dir, f"{debug_name}_mask.png"),
    #             mask_u8
    #         )

    #         # 4. Save mask overlay on image
    #         overlay = image.copy()
    #         mask_bool = np.asarray(obj_mask).astype(bool)

    #         overlay_vis = overlay.copy()
    #         overlay_vis[mask_bool] = (
    #             0.5 * overlay_vis[mask_bool] + 0.5 * np.array([255, 0, 0])
    #         ).astype(np.uint8)

    #         cv2.imwrite(
    #             os.path.join(debug_dir, f"{debug_name}_mask_overlay.png"),
    #             cv2.cvtColor(overlay_vis, cv2.COLOR_RGB2BGR)
    #         )

    #         # 5. Save grasps as readable text
    #         with open(os.path.join(debug_dir, f"{debug_name}_grasps.txt"), "w") as f:
    #             f.write(f"type(obj_grasps): {type(obj_grasps)}\n")
    #             f.write(f"len(obj_grasps): {None if obj_grasps is None else len(obj_grasps)}\n\n")

    #             if obj_grasps is not None:
    #                 for i, g in enumerate(obj_grasps):
    #                     f.write(f"[{i}] type: {type(g)}\n")
    #                     f.write(f"[{i}] repr: {repr(g)}\n")
    #                     f.write(f"[{i}] dict: {getattr(g, '__dict__', None)}\n\n")

    #         if self.vis:
    #             # Visualize grounding visual prompt
    #             visual_prompt, _ = self.grasp_ranker.prepare_image_prompt(
    #                 inp_prompt, req_data)
    #             marked_image_grasping = visual_prompt[-1]
    #             if save_grasp_path is not None:
    #                 os.makedirs(os.path.dirname(save_grasp_path), exist_ok=True)
    #                 Image.fromarray(marked_image_grasping).save(save_grasp_path)

    #         # _, _, grasp_indices = self.grasp_ranker.request(
    #         #     inp_prompt, req_data)

    #         # action['grasps'] = grasp_indices

    #         # fall back
    #         resp = self.grasp_ranker.request(inp_prompt, req_data)

    #         if (not resp) or (not isinstance(resp, (list, tuple))) or (len(resp) < 3) or (resp[2] is None) or (len(resp[2]) == 0):
    #             # keep default order (no re-ranking)
    #             # action['grasps'] is already set below / earlier
    #             print("[warn] grasp_ranker returned empty; using default grasp order")
    #         else:
    #             grasp_indices = resp[2]
    #             action['grasps'] = grasp_indices

    #     return action
