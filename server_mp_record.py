import socket
import struct
import io
from pathlib import Path

from PIL import Image
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from ofera.runtime.serving import receive_exact, send_message


def receive_blendshape_and_image(connection):
    """Read the recorder's two lengths followed by float32 scores and image bytes."""
    try:
        score_bytes, image_bytes = struct.unpack('>II', receive_exact(connection, 8))
        if score_bytes <= 0 or score_bytes > 4096 or score_bytes % 4 or not 0 < image_bytes <= 32 * 1024 * 1024:
            raise ValueError('Invalid recording packet lengths')
        scores = np.frombuffer(receive_exact(connection, score_bytes), dtype='<f4')
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite recording scores')
        image = Image.open(io.BytesIO(receive_exact(connection, image_bytes))).convert('RGB')
        return scores, np.asarray(image)
    except (EOFError, OSError, ValueError) as error:
        print(f'Recording connection closed: {error}')
        return None, None


def run_server(host='0.0.0.0', port=50051, *, subject_name, output_root, landmarker):
    if Path(subject_name).name != subject_name or subject_name in ('', '.', '..'):
        raise ValueError('Subject must be a plain identifier')
    filename = f'blendshape_scores_{subject_name}.npy'
    mediapipe_path = Path(output_root) / 'mp_npy_dir' / filename
    meta_path = Path(output_root) / 'meta_npy_dir' / filename
    for target in (mediapipe_path, meta_path):
        if target.exists():
            raise FileExistsError(target)
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((host, port))
    server_socket.listen(1)

    print(f"Server listening on {host}:{port}")

    dummy_payload = np.zeros((1, 1), dtype=np.float32).tobytes()

    base_options = python.BaseOptions(model_asset_path=landmarker)
    options = vision.FaceLandmarkerOptions(base_options=base_options,
                                            output_face_blendshapes=True,
                                            output_facial_transformation_matrixes=False,
                                            num_faces=1)
    mediapipe_detector = vision.FaceLandmarker.create_from_options(options)

    all_blend_scores = []
    meta_blend_scores = []

    SMOOTHING_FACTOR = 1
    prev_blend_scores = np.zeros([51], dtype=np.float32)

    while True:
        print("Waiting for Unity client.")
        conn, addr = server_socket.accept()
        print(f"Unity connected from {addr}")

        try:
            while True:
                meta_blendshape, image_np = receive_blendshape_and_image(conn)
                if meta_blendshape is None or image_np is None:
                    print("Unity disconnected.")
                    break
                try:
                    image = mp.Image(
                        image_format=mp.ImageFormat.SRGB, data=image_np
                    )

                    detection_result = mediapipe_detector.detect(image)

                    blend_scores = None

                    if len(detection_result.face_blendshapes) == 0:
                        blend_scores = prev_blend_scores
                    else:
                        # Post-process mediapipe face blendshape scores
                        blend_scores = detection_result.face_blendshapes[0]
                        blend_scores = np.array(list(map(lambda l: l.score, blend_scores)), dtype=np.float32)

                        blend_scores = blend_scores[1:]

                        # Smoothing blendshape scores
                        blend_scores = SMOOTHING_FACTOR*blend_scores + (1-SMOOTHING_FACTOR)*prev_blend_scores
                        # Preserve the original computation; changing it requires a separate fix.
                        blend_scores = np.clip(0, 1.0, blend_scores)
                        prev_blend_scores = blend_scores
                    if blend_scores.shape != (51,):
                        raise ValueError("Expected 51 MediaPipe scores")
                    all_blend_scores.append(blend_scores)
                    meta_blend_scores.append(meta_blendshape)

                except Exception as e:
                    print(f"MediaPipe inference failed: {e}")
                    send_message(conn, dummy_payload)
                    continue

                send_message(conn, dummy_payload)

        finally:
            print("Close connection.")
            conn.close()

            for path, scores in ((mediapipe_path, all_blend_scores), (meta_path, meta_blend_scores)):
                if scores:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, np.asarray(scores, dtype=np.float32))
                    print(f"Saved {len(scores)} frames to {path}")
            if not all_blend_scores:
                print("No paired frames were recorded.")
            break


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--landmarker", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=50051)
    args = parser.parse_args()
    run_server(args.host, args.port, subject_name=args.subject, output_root=args.output_root, landmarker=args.landmarker)
