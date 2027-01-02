import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import Sam2Model, Sam2Processor, Sam2VideoModel, Sam2VideoProcessor
from transformers.utils import logging
from models.pmpose import crop_athlete, load_pmpose, refine_peaks
from models.sam import masks_from_photo, prompt_pair

SAM_WEIGHTS = "facebook/sam2.1-hiera-large"
# Two skeletons closer than this, as a share of the athletes' size, are on the same person
SAME_PERSON = 0.06
# Without a rival to compare with, a skeleton this far from its own reference is on someone else
WRONG_PERSON = 0.2
GRAY = (124, 116, 104)


class AthletePoses:
    """SAM 2.1 and PMPose together on the GPU."""

    def __init__(self, device="cuda"):
        logging.set_verbosity_error()
        logging.disable_progress_bar()
        self.device = device
        self.photo_model = Sam2Model.from_pretrained(SAM_WEIGHTS).to(device).eval()
        self.photo_processor = Sam2Processor.from_pretrained(SAM_WEIGHTS)
        self.video_model = Sam2VideoModel.from_pretrained(SAM_WEIGHTS).to(device).eval()
        self.video_processor = Sam2VideoProcessor.from_pretrained(SAM_WEIGHTS)
        self.pose_model = load_pmpose(hf_hub_download("vrg-prague/BBoxMaskPose", "PMPose/PMPose-h-1.0.0.pth"), device=device)

    def masks_from_photo(self, photo, poses):
        return masks_from_photo(self.photo_model, self.photo_processor, photo, poses)

    @torch.inference_mode()
    def masks_from_video(self, photos, poses):
        """Follow both athletes from their (2, 17, 3) poses in the first photo and return their masks in every photo."""
        height, width = photos[0].shape[:2]
        prompts = prompt_pair(poses, (width, height))
        if prompts is None:
            return [[None, None] for _ in photos]
        frames = [cv2.resize(photo, (width, height)) for photo in photos]
        session = self.video_processor.init_video_session(video=frames, inference_device=self.device, video_storage_device="cpu", dtype=torch.bfloat16)
        self.video_processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=[1, 2], input_points=[prompts[0]], input_labels=[prompts[1]])
        masks = []
        with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16):
            self.video_model(inference_session=session, frame_idx=0)
            for photo, output in zip(photos, self.video_model.propagate_in_video_iterator(session, start_frame_idx=0)):
                size = [list(photo.shape[:2])]
                found = self.video_processor.post_process_masks([output.pred_masks.float().cpu()], original_sizes=size, binarize=False)[0][:, 0]
                exclusive = ((found > 0) & (found == found.max(dim=0).values)).numpy()
                masks.append([exclusive[session.obj_ids.index(athlete)] for athlete in (1, 2)])
        return masks

    @torch.inference_mode()
    def poses_from_masks(self, photos, masks, batch=16):
        """Return a (17, 3) pose for each photo and mask, all NaN when the mask is empty."""
        poses = np.full((len(photos), 17, 3), np.nan, dtype=np.float32)
        for start in range(0, len(photos), batch):
            rows, crops = [], []
            for row in range(start, min(start + batch, len(photos))):
                crop = crop_athlete(photos[row], masks[row]) if masks[row] is not None else None
                if crop is not None:
                    rows.append(row)
                    crops.append(crop)
            if not rows:
                continue
            inputs = torch.from_numpy(np.stack([crop[0] for crop in crops])).float().to(self.device)
            with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16):
                maps, scores = self.pose_model(inputs)
            for row, (_, center, scale), heat, score in zip(rows, crops, maps.cpu().numpy(), scores.cpu().numpy()):
                points = refine_peaks(heat) / [47, 63] * scale + center - scale / 2
                poses[row] = np.column_stack([points, score])[:17]
        return poses

    def pose_pairs(self, photos, masks, references):
        """Return (N, 2, 17, 3) poses, without the skeletons that landed on the other athlete."""
        poses = self.poses_from_masks([photo for photo in photos for _ in (0, 1)], [mask for pair in masks for mask in pair])
        poses = poses.reshape(len(photos), 2, 17, 3)
        repeated = [row for row in range(len(photos)) if same_person(poses[row, 0], poses[row, 1])]
        losers = [pick_wrong(poses[row], references[row]) for row in repeated]
        # Second try for the wrong one, with the rival painted over
        covered = []
        for row, loser in zip(repeated, losers):
            photo = photos[row].copy()
            photo[masks[row][1 - loser] & ~masks[row][loser]] = GRAY
            covered.append(photo)
        retried = self.poses_from_masks(covered, [masks[row][loser] for row, loser in zip(repeated, losers)])
        for row, loser, pose in zip(repeated, losers, retried):
            poses[row, loser] = np.nan if same_person(pose, poses[row, 1 - loser]) else pose
        return np.stack([drop_wrong(pair, reference) for pair, reference in zip(poses, references)])


def distance(first, second, size):
    return np.median(np.linalg.norm(first[5:, :2] - second[5:, :2], axis=1)) / size


def athletes_size(*poses):
    points = np.concatenate([pose[5:, :2] for pose in poses])
    points = points[~np.isnan(points[:, 0])]
    return np.ptp(points, axis=0).max() if len(points) else np.nan


def same_person(first, second):
    return bool(distance(first, second, athletes_size(first, second)) < SAME_PERSON)


def pick_wrong(pair, reference):
    # The athlete whose reference is missing or farther away
    far = [distance(pair[a], reference[a], 1) for a in (0, 1)]
    return int(np.argmax(np.nan_to_num(far, nan=np.inf)))


def drop_wrong(pair, reference):
    pair = pair.copy()
    size = athletes_size(*pair, *reference)
    own = [distance(pair[a], reference[a], size) for a in (0, 1)]
    rival = [distance(pair[a], reference[1 - a], size) for a in (0, 1)]
    for a in (0, 1):
        no_rival = np.isnan(rival[a]) and np.isnan(pair[1 - a, 0, 0])
        if rival[a] < SAME_PERSON or rival[a] < own[a] or (no_rival and own[a] > WRONG_PERSON):
            pair[a] = np.nan
    return pair
