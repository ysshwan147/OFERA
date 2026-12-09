"""Extract ordered MediaPipe features, retaining frame IDs and failed rows."""
import argparse
from pathlib import Path
import numpy as np


def main():
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--landmarker", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    if Path(a.output).suffix != '.npz':
        raise ValueError('Output must end in .npz')
    if not Path(a.landmarker).is_file():
        raise FileNotFoundError(a.landmarker)
    paths = sorted(Path(a.images).glob("*.png"))
    if not paths:
        raise ValueError("No PNG frames found")
    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=a.landmarker), output_face_blendshapes=True, num_faces=1)
    rows, valid, names = [], [], None
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for path in paths:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f'Cannot decode image: {path}')
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            scores = result.face_blendshapes[0][1:] if result.face_blendshapes else None
            if scores:
                if len(scores) != 51:
                    raise ValueError(f'Expected 51 blendshapes: {path}')
                current = [s.category_name for s in scores]
                if names is not None and current != names:
                    raise ValueError("Blendshape order changed")
                names = current
            rows.append([s.score for s in scores] if scores else [np.nan]*51)
            valid.append(scores is not None)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, blendshapes=np.asarray(rows, dtype=np.float32), frame_ids=np.asarray([f.stem for f in paths]), valid=np.asarray(valid), names=np.asarray(names or []))


if __name__ == "__main__":
    main()
