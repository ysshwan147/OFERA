"""Read-only preflight for the documented tracker-to-avatar training recipe."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo', default='/work')
p.add_argument('--input', default='/input')
p.add_argument('--insta', default='/insta')
p.add_argument('--fate', default='/opt/ofera-training/FateAvatar')
a = p.parse_args()
groups = {
    a.repo: ['weights/mlp/best_mlp_model.pth', 'weights/mlp/stats.npz',
             'weights/linear_meta_to_mediapipe.pkl', 'weights/bs_param_names.npy',
             'weights/face_landmarker_v2_with_blendshapes.task',
             'FateAvatar/weights/generic_model.pkl'],
    a.input: ['canonical.obj', 'input', 'checkpoint', 'mesh'],
    a.insta: ['scripts/transforms.py', 'scripts/simplification.py', 'scripts/postprocess.py',
              'scripts/topology/average.npy', 'scripts/topology/head_idxs.npy',
              'scripts/topology/template_face_sparse.npy', 'scripts/topology/flame_vertices_mask.npy',
              'scripts/dependencies/RobustVideoMatting/inference.py',
              'scripts/dependencies/RobustVideoMatting/model/rvm_resnet50.pth',
              'scripts/dependencies/face-parsing.PyTorch/test.py',
              'scripts/dependencies/face-parsing.PyTorch/res/cp/79999_iter.pth'],
    a.fate: ['config/fateavatar.yaml'] + ['weights/' + x for x in [
        'generic_model.pkl', 'GFPGANv1.3.pth', 'shape_predictor_68_face_landmarks.dat',
        'head_template_mouth_close.obj', 'landmark_embedding.npy',
        'modnet_webcam_portrait_matting.ckpt', 'parsing_parsenet.pth', 'FLAME_masks.pkl',
        'spherehead-ckpt-025000.pkl', 'detection_Resnet50_Final.pth', 'vgg16.pt', '79999_iter.pth']]
        + ['submodules/3DDFA_V2/' + x for x in [
            'configs/mb1_120x120.yml', 'configs/bfm_noneck_v3.pkl',
            'configs/param_mean_std_62d_120x120.pkl', 'configs/tri.pkl',
            'weights/mb1_120x120.pth', 'FaceBoxes/weights/FaceBoxesProd.pth']],
}
missing = [str(Path(root) / name) for root, names in groups.items()
           for name in names if not (Path(root) / name).exists()]
for name in missing:
    print('MISSING:', name)
frame_sets = {}
for folder, pattern in [('input', '*.png'), ('checkpoint', '*.frame'), ('mesh', '*.ply')]:
    ids = {q.stem for q in (Path(a.input) / folder).glob(pattern) if q.is_file()}
    frame_sets[folder] = ids
    print(folder, len(ids))
    if not ids:
        missing.append(folder)
for folder in ('input', 'mesh'):
    if frame_sets[folder] != frame_sets['checkpoint']:
        missing.append(f'{folder} frame names differ from checkpoint/*.frame')
        print('MISMATCH:', missing[-1])
source = Path(a.insta) / 'scripts/transforms.py'
if source.is_file() and "['exp', 'eyelids', 'eyes', 'jaw', 'shape']" not in source.read_text():
    missing.append('INSTA transforms.py must include the documented FLAME export patch')
    print('MISSING:', missing[-1])
if missing:
    raise SystemExit(1)
print('PASS: recipe assets present and input/checkpoint/mesh file stems match')
