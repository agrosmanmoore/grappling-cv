import cv2
import numpy as np
import torch


def prompt_points(pose, size, amount=6):
    candidates = pose[[0, *range(5, 17)]]
    inside = (candidates[:, 0] >= 0) & (candidates[:, 1] >= 0) & (candidates[:, 0] < size[0]) & (candidates[:, 1] < size[1])
    good = candidates[inside & (candidates[:, 2] > 0.5)]
    if len(good) == 0:
        good = candidates[inside]
    if len(good) == 0:
        return None
    good = good[np.argsort(-good[:, 2])]
    taken = [0]
    while len(taken) < min(amount, len(good)):
        distance = np.linalg.norm(good[:, None, :2] - good[None, taken, :2], axis=-1).min(axis=1)
        taken.append(int(distance.argmax()))
    return good[taken, :2]


def prompt_pair(poses, size):
    points = np.concatenate([p[:, :2] for p in poses])
    reach = 0.06 * np.ptp(points, axis=0).max()
    chosen = []
    for own, rival in [(poses[0], poses[1]), (poses[1], poses[0])]:
        own = own.copy()
        ambiguous = np.linalg.norm(own[:, None, :2] - rival[None, :, :2], axis=-1).min(axis=1) < reach
        if (~ambiguous[5:]).sum() >= 3:
            own[ambiguous, 2] = 0
        chosen.append(prompt_points(own, size))
    if chosen[0] is None or chosen[1] is None:
        return None
    points = [np.concatenate([chosen[a], chosen[1 - a]]).tolist() for a in (0, 1)]
    labels = [[1] * len(chosen[a]) + [0] * len(chosen[1 - a]) for a in (0, 1)]
    return points, labels


@torch.inference_mode()
def masks_from_photo(model, processor, photo, poses):
    """Segment both athletes of an RGB photo from their (2, 17, 3) poses; a missing pose is all NaN."""
    size = photo.shape[1], photo.shape[0]
    pair = prompt_pair(poses, size) if not np.isnan(poses[:, 0, 0]).any() else None
    athletes = [a for a in (0, 1) if not np.isnan(poses[a, 0, 0])]
    if pair is None:
        single = {a: prompt_points(poses[a], size) for a in athletes}
        athletes = [a for a in athletes if single[a] is not None]
        points, labels = [single[a].tolist() for a in athletes], [[1] * len(single[a]) for a in athletes]
    else:
        points, labels = pair
    masks = [None, None]
    if not athletes:
        return masks
    inputs = processor(images=photo, input_points=[points], input_labels=[labels], return_tensors="pt").to(model.device)
    with torch.autocast(model.device.type, dtype=torch.bfloat16):
        logits = model(**inputs, multimask_output=False).pred_masks
    found = processor.post_process_masks(logits.float().cpu(), inputs["original_sizes"].cpu(), binarize=False)[0][:, 0]
    for k, a in enumerate(athletes):
        masks[a] = ((found[k] > 0) & (found[k] == found.max(dim=0).values)).numpy()
    return masks


@torch.inference_mode()
def masks_from_clip(model, processor, frames, start_poses):
    """Track both athletes from the (2, 17, 3) poses of the first RGB frame to the last one and return their masks there."""
    target = frames[-1]
    size = target.shape[1], target.shape[0]
    resized, scale = [], None
    for photo in frames:
        if scale is None:
            scale = np.array(size) / [photo.shape[1], photo.shape[0]]
        resized.append(cv2.resize(photo, size))
    start = start_poses.copy()
    start[:, :, :2] *= scale
    pair = prompt_pair(start, size)
    if pair is None:
        return [None, None]
    session = processor.init_video_session(video=resized, inference_device=model.device, video_storage_device="cpu", dtype=torch.bfloat16)
    processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=[1, 2], input_points=[pair[0]], input_labels=[pair[1]])
    with torch.autocast(model.device.type, dtype=torch.bfloat16):
        model(inference_session=session, frame_idx=0)
        for output in model.propagate_in_video_iterator(session):
            last = output
    found = processor.post_process_masks([last.pred_masks.float().cpu()], original_sizes=[[size[1], size[0]]], binarize=False)[0][:, 0]
    exclusive = ((found > 0) & (found == found.max(dim=0).values)).numpy()
    return [exclusive[session.obj_ids.index(a + 1)] for a in (0, 1)]


def save_masks(path, masks, shape):
    kept = np.array([m is not None and bool(m.any()) for m in masks])
    stack = np.stack([m if k else np.zeros(shape, dtype=bool) for m, k in zip(masks, kept)])
    np.savez_compressed(path, masks=np.packbits(stack), shape=stack.shape, kept=kept)


def load_masks(path):
    stored = np.load(path)
    masks = np.unpackbits(stored["masks"], count=int(np.prod(stored["shape"]))).reshape(stored["shape"]).astype(bool)
    return [m if k else None for m, k in zip(masks, stored["kept"])]
