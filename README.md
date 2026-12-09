# OFERA: Blendshape-driven 3D Gaussian Control for Occluded Facial Expression to Realistic Avatars in VR

[Project page](https://ysshwan147.github.io/projects/ofera/) · [Paper](https://arxiv.org/abs/2602.01748)

![OFERA overview](assets/teaser.png)

OFERA animates a 3D Gaussian avatar from headset blendshapes. Blendshape
Distribution Alignment (BDA) aligns the headset coefficients, the Expression
Parameter Mapper (EPM) predicts FLAME parameters, and the Mapper-integrated
Avatar (MiA) is trained with those predictions. A Python server streams
Gaussian updates to Unity.

## Setup

```bash
git clone --recursive https://github.com/ysshwan147/OFERA.git
cd OFERA
```

### Windows inference

The tested setup uses Windows 11, an RTX 4090, CUDA 11.8, Python 3.10,
PyTorch 2.6.0, PyTorch3D 0.7.8, and Unity 2021.3.45f1.

```powershell
conda create -n ofera python=3.10
conda activate ofera
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install pytorch3d==0.7.8+pt2.6.0cu118 --extra-index-url https://miropsota.github.io/torch_packages_builder
python -m pip install -r requirements.txt
```

Build the CUDA extensions from a Visual Studio 2019 x64 Native Tools Command
Prompt with the CUDA toolkit available. The architecture below is for RTX 4090.

```bat
conda activate ofera
set DISTUTILS_USE_SDK=1
set TORCH_CUDA_ARCH_LIST=8.9
set FORCE_CUDA=1
set CUDAFLAGS=--use_fast_math
set CXXFLAGS=/O2
git clone --recursive https://github.com/camenduru/simple-knn.git
python -m pip install -v --no-build-isolation --no-cache-dir -e simple-knn
git clone --recursive https://github.com/graphdeco-inria/diff-gaussian-rasterization.git
python -m pip install -v --no-build-isolation --no-cache-dir -e diff-gaussian-rasterization
```

In the editable `simple-knn/simple_knn/__init__.py`, make sure the package
exports its compiled module with `from . import _C`.

### Weights and avatar checkpoints

- From the [OFERA weights archive](https://drive.google.com/file/d/175jf1luYUYzwZ4Pb13N-UZxc1q8TeSqO/view?usp=sharing),
  copy `best_mlp_model.pth` and `stats.npz` to `weights/mlp/`. Keep the
  current BDA checkpoint supplied by Git at `weights/linear_meta_to_mediapipe.pkl`.
- Prepare the pretrained files needed by [FateAvatar](https://github.com/zjwfufu/FateAvatar#installation)
  under `FateAvatar/weights/`. Matrix uses `weights/mat_final.npy` from
  [EMAGE](https://huggingface.co/datasets/haiyangliu0/BEAT2_Tools/blob/main/mat_final.npy).
  Linear uses `weights/linear/{bs2exp,bs2jaw,bs2eye}.npy`.
- Train or provide an avatar for the target subject. Each avatar workspace
  contains `identity_dict.pkl` and `checkpoints_fullhead/fullhead.pth`.
  For comparison, prepare the same subject's MiA and original-FLAME baseline
  workspaces separately.

```powershell
python -m ofera.epm.check_epm --weights weights/mlp --device cuda
```

## Unity inference

1. Clone the `OFERA` branch of the [viewer fork](https://github.com/ysshwan147/GaussianSplattingVRViewerUnity/tree/OFERA).
   Copy `GaussianSplattingVRViewer/Assets/GaussianSplattingPlugin` from the fork
   into `Unity/OFERA/Assets/`.
2. Open `Unity/OFERA` in Unity 2021.3.45f1. Use
   `Assets/Scenes/ARKit2FLAMEGaussianAvatars_Experiment.unity` for comparisons.
   Set the `ARKit2GaussianAvatars` component to the server address and port
   (`127.0.0.1:50051` for the same PC).
3. Start one of the following servers, wait for `Listening`, then start
   Quest Link and enter Play mode in Unity.

```powershell
python server.py --subject SUBJECT --avatar-workspace avatars/SUBJECT/ofera
```

The comparison server loads six conditions for the subject:

```powershell
python server_comparison.py --subject SUBJECT --avatar-workspace avatars/SUBJECT/ofera --baseline-workspace avatars/SUBJECT/baseline
```

For a single Matrix or Linear condition, run `server.py --method matrix` or
`server.py --method linear` with `--subject` and `--baseline-workspace`.
For custom mapping weights, use `--weights` for EPM and
`--linear-weights` for Linear. Both servers use TCP port 50051 by default.

| Key | Action |
| --- | --- |
| 1 / 2 | Matrix / Linear |
| 3 / 4 | Without BDA / without MiA |
| 5 / 6 | Full OFERA / without BDA and MiA |
| 8 | Show the ARKit tracking avatar |
| T / F | Start / stop expression streaming |
| M | Toggle expression mirroring for the streamed avatar |

The experiment scene starts with the ARKit tracking avatar. Press a number key
to show a Gaussian avatar, then press T to stream expressions. In single-server
mode, 5 selects the model offered by the server. Stop streaming before switching
conditions or returning to the ARKit avatar. To reconnect after
leaving Play mode, enter Play mode again.

Expression mirroring defaults to off. The Unity client swaps left/right
blendshape channels before sending them. The ARKit preview keeps its own scene
settings.

To replay your own recorded blendshapes in `ARKitPlayGaussianAvatars.unity`,
set `Load File Path` on `BlendshapeReplayer` to an absolute CSV path or a
filename in the configured recording folder.

### Face retargeting

In the scene hierarchy, find `MirroredObjects/BlendshapeMappingExampleARKIT_A2E - Mirrored/FaceRetargeter`.
Use `arkit_retarget_a2e_v10` and set these eye mappings to weight 1.0.

| Source | Target | Source | Target |
| --- | --- | --- | --- |
| EyesLookUpL | eyeLookUpLeft | EyesLookUpR | eyeLookUpRight |
| EyesLookDownL | eyeLookDownLeft | EyesLookDownR | eyeLookDownRight |
| EyesLookLeftL | eyeLookOutLeft | EyesLookLeftR | eyeLookInRight |
| EyesLookRightL | eyeLookInLeft | EyesLookRightR | eyeLookOutRight |

## Training on Linux

Build the training image from the repository root. See [Docker setup](docker/README.md)
and [required inputs and assets](docker/PREREQUISITES.md) before running training.

```bash
docker build --progress=plain -f docker/Dockerfile -t ofera-training .
```

### BDA fitting

In the OFERA Python environment, use directories of matching Meta and
MediaPipe `.npy` files with aligned frames
and 51 channels in the released blendshape order. The fitter uses every pair
from the two directories. The captures used to fit the distributed weights are
private.

```bash
python -m ofera.bda.train --meta-dir /path/to/meta --mediapipe-dir /path/to/mediapipe \
  --output runs/bda/linear_meta_to_mediapipe.pkl
```

### EPM training

From the OFERA repository root, start the built image with your dataset root
mounted read-only. Set `GPU_DEVICE` to the host GPU you intend to use.

```bash
export EPM_DATA=/absolute/path/to/datasets
export GPU_DEVICE=0
docker run --rm -it --gpus "device=$GPU_DEVICE" \
  -v "$PWD:/work" -v "$EPM_DATA:/datasets:ro" ofera-training bash
```

Use one of the dataset layouts described by the loader
(`insta`, `NeRSemble-dataset`, `ava-256-dataset`). A canonical subject file is
`DATASET_ROOT/DATASET_NAME/SUBJECT/epm_pairs.npz` with aligned `blendshapes`
(51 columns), `targets` (68 columns), and unique `frame_ids`.
Use a subject-disjoint JSON split with `train`, `validation`, and `test`
entries. [configs/split.json](configs/split.json) shows the format.

```bash
python -m ofera.epm.train --input_path /datasets \
  --split-manifest configs/split.json --output_path runs/epm --num_epoch 1
```

Use your own split manifest when training on a different set of subjects.
For older INSTA and NeRSemble layouts, use `--legacy-subdir` if a subject has
multiple capture directories.
Increase the epoch count for your training run. The output contains the
validation-best model, its training-set normalization statistics, and test metrics.

### Avatar training

Use processed INSTA-format data containing original tracker FLAME for the
baseline. For MiA, create a separate dataset copy, and apply EPM predictions
to its expression, jaw, and eye files using matching frame IDs.

```bash
python -m ofera.mia --input /path/to/features.npz --weights weights/mlp \
  --device cuda --output runs/subject-01/epm-parameters \
  --apply-to-dataset /path/to/mia-dataset-copy
```

Train either condition with `python -m ofera.train_avatar` using the desired
dataset in `--data`. The [Docker training guide](docker/README.md#train-an-avatar-from-prepared-insta-data)
shows the FateAvatar arguments and output layout. Its full MiA workflow also
prepares the INSTA data and features from processed tracker output.

### Offline evaluation

Use `ofera.data.merge_tracker` and `ofera.data.preprocess` to build aligned
tracker and feature archives. The [offline evaluation guide](docker/README.md#offline-evaluation)
shows how to generate EPM, Matrix and Linear predictions and compute parameter
and vertex errors with a prepared metrical-tracker checkout.

## Acknowledgements

- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [FateAvatar](https://github.com/zjwfufu/FateAvatar)
- [GaussianSplattingVRViewerUnity](https://github.com/clarte53/GaussianSplattingVRViewerUnity)
- [MediaPipe blendshapes-to-FLAME](https://github.com/PeizhiYan/mediapipe-blendshapes-to-flame)
- [EMAGE](https://github.com/PantoMatrix/PantoMatrix)

## Citation

```bibtex
@article{yang2026ofera,
  title={OFERA: Blendshape-driven 3D Gaussian Control for Occluded Facial Expression to Realistic Avatars in VR},
  author={Yang, Seokhwan and Yoon, Boram and Kang, Seoyoung and Song, Hail and Woo, Woontack},
  journal={arXiv preprint arXiv:2602.01748},
  year={2026}
}
```

## License

The original OFERA code uses the [MIT License](LICENSE). Third-party code and
assets are governed by their respective terms. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
