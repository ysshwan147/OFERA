# Inputs required before the Docker recipe

The clean-image test proves package installation from a public CUDA base. It
used existing tracker output, INSTA code/topology and pretrained files mounted
from the server. It did not recreate tracking from raw video, download every
model automatically, or test a brand-new Windows/Quest installation.

## Host and code

Use Linux Docker with NVIDIA Container Toolkit, a compatible NVIDIA driver,
network access to package/model hosts, and available disk space for CUDA builds
and generated training data. The tested GPU was RTX3090 (architecture8.6).
For another architecture use `--build-arg CUDA_ARCH_LIST=YOUR_ARCH` with the
Docker build. Windows inference uses the original README's separate environment.

The build needs actual source files, not empty submodule placeholders:
`FateAvatar/submodules/{simple-knn,diff-gaussian-rasterization,nvdiffrast,3DDFA_V2}`.
Use the repository's existing external-source layout; do not replace those
directories or run installation builds in the shared external checkout.

## INSTA

The verified INSTA revision is commit
`a6abf7df311bd6b2de7ce5087581e3813120d788`, with a modified
`scripts/transforms.py`. Plain upstream exports only expression; the verified
recipe needs eyelids/eyes/jaw/shape as well. The exact diff is preserved in
[patches/insta-transforms.patch](patches/insta-transforms.patch).

For a **new, privately owned dependency copy**, prepare it as follows on the host:

```bash
# Start in your OFERA checkout.
export OFERA_REPO="$PWD"
git clone --recursive https://github.com/Zielon/INSTA.git /your/dependencies/INSTA
git -C /your/dependencies/INSTA checkout a6abf7df311bd6b2de7ce5087581e3813120d788
git -C /your/dependencies/INSTA submodule update --init --recursive
git -C /your/dependencies/INSTA apply --check "$OFERA_REPO/docker/patches/insta-transforms.patch"
git -C /your/dependencies/INSTA apply "$OFERA_REPO/docker/patches/insta-transforms.patch"
export INSTA_REPO=/your/dependencies/INSTA
```

Mount the prepared copy at `/insta:ro`.
It must contain `scripts/topology/{average,head_idxs,template_face_sparse,flame_vertices_mask}.npy`,
RobustVideoMatting code and `model/rvm_resnet50.pth`, and face-parsing.PyTorch
code and `res/cp/79999_iter.pth`. Follow each dependency's bundled README for
download/access instructions. Docker does not supply these files.

## Models and tracker input

Prepare the [OFERA weights](../README.md#weights-and-avatar-checkpoints).
Obtain external pretrained assets through the bundled
[FateAvatar guide](../FateAvatar/README.md) and 3DDFA's configs/weights readmes;
the training image does not redistribute them or grant model/data access.
`FATE_ASSETS` can be a dedicated asset-only directory with this layout:

```text
weights/
  generic_model.pkl  FLAME_masks.pkl  landmark_embedding.npy
  head_template_mouth_close.obj  spherehead-ckpt-025000.pkl
  GFPGANv1.3.pth  vgg16.pt  shape_predictor_68_face_landmarks.dat
  modnet_webcam_portrait_matting.ckpt  parsing_parsenet.pth
  detection_Resnet50_Final.pth  79999_iter.pth
submodules/3DDFA_V2/
  configs/mb1_120x120.yml
  configs/bfm_noneck_v3.pkl
  configs/param_mean_std_62d_120x120.pkl  configs/tri.pkl
  weights/mb1_120x120.pth
  FaceBoxes/weights/FaceBoxesProd.pth
```

Keep the complete original 3DDFA configs directory when mounting it: mounting
an incomplete directory hides image files. The above lists the primary runtime
files; `check_inputs.py` checks the documented recipe, not all possible stages.
Additional libraries can download pretrained files on first use, so the first
run needs network access (e.g. torchvision/LPIPS/face detectors).

`TRACKER_INPUT` is already processed tracking data, not a raw video directory:

```text
canonical.obj
input/FRAME.png
checkpoint/FRAME.frame
mesh/FRAME.ply
depth/FRAME.png             # when supplied by the tracker
```

Frame IDs and corresponding image/mesh/FLAME/camera values must agree. The
transforms exporter reads `flame` (including eyelids), `opencv`, `img_size`
and `frame_id` from trusted `.frame` files. Existing `checkpoint.npz` and
`checkpoint_mlp.npz` are unnecessary for validation. It recreates the
merged archive from the frame files and exports MiA parameters as separate
per-frame text files. Raw video tracking uses metrical-tracker's own setup.

Inside the documented Docker mounts, run before allocating training time:

```bash
python docker/check_inputs.py
```

The read-only check reports missing files and differences between PNG, frame
and mesh filename sets. It does not decode the assets or read tracker payloads.

## Training to inference boundary

The default `server.py` requires only the EPM-integrated avatar workspace.
Matrix, Linear and the comparison server use a baseline workspace.

EPM training creates a timestamp directory with model+stats; the standard MiA
recipe deliberately uses released `weights/mlp`. To experiment with the new EPM,
pass that timestamp directory as `--weights` to `ofera.mia`,
`ofera.runtime.check_runtime`, and `server.py`. Train a separate MiA workspace for that mapper.
The complete train-new-EPM -> train-MiA-with-new-EPM combination has not been run;
the validated combination is new EPM training/reload plus released-EPM MiA.

The default FateAvatar baseline uses a full-head avatar trained on the
tracker's original FLAME. Follow [avatar training](README.md#train-an-avatar-from-prepared-insta-data).
For a paired run, preserve an independent copy of the original INSTA data
before applying EPM.

For Windows transfer each workspace's `identity_dict.pkl` and
`checkpoints_fullhead/fullhead.pth` preserving the directory layout. Keep logs
and configs as provenance. No dataset symlink is needed for inference. Prepare
Windows OFERA/FateAvatar/linear mapping assets and native dependencies using the
repository [README](../README.md#unity-inference). Pass `--avatar-workspace`
for single EPM, `--baseline-workspace` for single Matrix or Linear, or both
for `server_comparison.py`.
The default TCP port is 50051. Unity's endpoint must match the Python host and port.
