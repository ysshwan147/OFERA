"""Preserved legacy filtering and failure-index semantics; paths are explicit."""
import os
import json
import argparse
from typing import Tuple
import numpy as np
import torch
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from tqdm import tqdm

def arkit_extract(paths: Tuple[str, str], landmarker):
    input_path, output_path = paths
    base_options = BaseOptions(model_asset_path=landmarker, delegate='CPU')
    options = vision.FaceLandmarkerOptions(base_options=base_options, output_face_blendshapes=True, output_facial_transformation_matrixes=False, num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)
    os.makedirs(output_path, exist_ok=True)
    detect_fail_list = []
    video_bs_param_scores = []
    smoothed_video_bs_param_scores = []
    bs_param_names = None
    prev_bs_param_scores = np.zeros([51], dtype=np.float32)
    smoothed_frame_bs_param_scores = np.zeros([51], dtype=np.float32)
    SMOOTHING_FACTOR = 0.8
    base_landmarks = None
    base_yaw_deg = None
    base_pitch_deg = None
    for image_file in sorted(os.listdir(input_path)):
        if not image_file.lower().endswith('.png'):
            continue
        image_path = os.path.join(input_path, image_file)
        frame = cv2.imread(image_path)
        if frame is None:
            print(f'Warning: failed to read {image_path}')
            detect_fail_list.append(image_path)
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = detector.detect(mp_image)
        if not detection_result.face_blendshapes:
            print(f'Warning: no face detected in {image_path}')
            detect_fail_list.append(image_path)
            continue
        not_frontal = False
        try:
            landmarks = detection_result.face_landmarks[0]
            left_eye = landmarks[33]
            right_eye = landmarks[263]
            nose_tip = landmarks[1]
            mouth_bottom = landmarks[17]
            eye_center_x = (left_eye.x + right_eye.x) / 2
            eye_center_z = (left_eye.z + right_eye.z) / 2
            yaw_rad = np.arctan2(nose_tip.x - eye_center_x, nose_tip.z - eye_center_z)
            yaw_deg = np.degrees(yaw_rad)
            pitch_rad = np.arctan2(nose_tip.y - mouth_bottom.y, nose_tip.z - mouth_bottom.z)
            pitch_deg = np.degrees(pitch_rad)
            if base_landmarks is None:
                base_yaw_deg = yaw_deg
                base_pitch_deg = pitch_deg
                base_landmarks = landmarks
                print(f'First frame baseline set in {image_path}: yaw={base_yaw_deg:.2f}, pitch={base_pitch_deg:.2f}')
            yaw_diff = (yaw_deg - base_yaw_deg + 180) % 360 - 180
            pitch_diff = (pitch_deg - base_pitch_deg + 180) % 360 - 180
            if yaw_diff > 20:
                print(f'Non-frontal face detected in {image_path} (yaw: {yaw_deg:.2f}, pitch: {pitch_deg:.2f})')
                detect_fail_list.append(image_path)
                not_frontal = True
        except Exception as e:
            print(f'[!] Failed to compute yaw/pitch for {image_path}: {e}')
            detect_fail_list.append(image_path)
            not_frontal = True
        if not_frontal:
            continue
        blendshapes = detection_result.face_blendshapes[0]
        frame_bs_param_scores = np.array([b.score for b in blendshapes])
        if bs_param_names is None:
            smoothed_frame_bs_param_scores = frame_bs_param_scores.copy()
        else:
            smoothed_frame_bs_param_scores = SMOOTHING_FACTOR * frame_bs_param_scores + (1 - SMOOTHING_FACTOR) * prev_bs_param_scores
            smoothed_frame_bs_param_scores = np.clip(0, 1.0, smoothed_frame_bs_param_scores)
        prev_bs_param_scores = smoothed_frame_bs_param_scores
        video_bs_param_scores.append(frame_bs_param_scores)
        smoothed_video_bs_param_scores.append(smoothed_frame_bs_param_scores)
        if bs_param_names is None:
            bs_param_names = [b.category_name for b in blendshapes]
    if not video_bs_param_scores:
        raise RuntimeError('No valid frames processed with face detection.')
    video_bs_param_scores = np.stack(video_bs_param_scores, axis=0)
    smoothed_video_bs_param_scores = np.stack(smoothed_video_bs_param_scores, axis=0)
    features_path = os.path.join(output_path, 'video_bs_param_scores_filtered.npy')
    np.save(features_path, video_bs_param_scores)
    print(f"Saved ARKit blendshape coefficients to {features_path}")
    return detect_fail_list

def merge_frames_to_npz(frame_dir, output_path, failures, keys_to_include=['exp', 'jaw', 'eyes', 'shape', 'R', 't', 'fl', 'pp']):
    frame_files = sorted([f for f in os.listdir(frame_dir) if f.endswith('.frame')])
    frame_files.insert(0, 'dummy.frame')
    num_frames = len(frame_files)
    valid_indices = sorted(set(range(num_frames)) - failures)
    frame_files = [frame_files[i] for i in valid_indices]
    frame_files = frame_files[1:]
    collected = {key: [] for key in keys_to_include}
    for fname in tqdm(frame_files, desc='Merging frames'):
        fpath = os.path.join(frame_dir, fname)
        frame = torch.load(fpath, map_location='cpu', weights_only=False)
        flame = frame['flame']
        cam = frame['camera']
        for key in keys_to_include:
            if key in flame:
                collected[key].append(flame[key])
            elif key in cam:
                collected[key].append(cam[key])
            else:
                print(f"Key '{key}' missing in {fname}")
    for key in collected:
        collected[key] = np.stack(collected[key], axis=0)
        collected[key] = collected[key].squeeze(axis=1)
    np.savez(output_path, **collected)
    print(f'Saved merged data to {output_path}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    extract = commands.add_parser('extract', help='Extract features with the original filtering')
    extract.add_argument('--images', required=True)
    extract.add_argument('--landmarker', required=True)
    merge = commands.add_parser('merge', help='Apply original failure indices to tracker frames')
    merge.add_argument('--frames', required=True)
    for command in (extract, merge):
        command.add_argument('--output', required=True)
        command.add_argument('--failures-json', required=True, help='Original zero-based image failure indices')
    args = parser.parse_args()
    from pathlib import Path
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    if args.command == 'extract':
        if Path(args.failures_json).exists():
            raise FileExistsError(args.failures_json)
        failed = arkit_extract((args.images, args.output), args.landmarker)
        ordered = sorted(os.listdir(args.images))
        indices = [ordered.index(Path(path).name) for path in failed]
        Path(args.failures_json).write_text(json.dumps(indices), encoding='utf-8')
    else:
        indices = set(json.loads(Path(args.failures_json).read_text(encoding='utf-8')))
        indices.discard(0)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        merge_frames_to_npz(args.frames, args.output, indices)


if __name__ == '__main__':
    main()
