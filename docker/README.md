# OFERA training on Linux

This guide covers the Docker build, input checks, mounts and training.
The image uses Python 3.10 in
`/opt/ofera-venv` and a CUDA 11.8 development image.

Build from the OFERA repository root (Docker with NVIDIA runtime required):

```bash
docker build --progress=plain -f docker/Dockerfile \
  -t ofera-training .
```

The Dockerfile-specific ignore file excludes weights, captures, Unity, run
outputs and native binaries.
The PyTorch install step allows a 120-second network read timeout. If a wheel
download times out, rerun the same build command to reuse completed layers.

The build recompiles native extensions in an image-owned FateAvatar source
copy. PyTorch3D v0.7.7 is fetched separately and its resolved commit
is recorded in `/opt/ofera-training/pytorch3d.commit`. Installed Python packages
are recorded in `/opt/ofera-training/installed.freeze.txt`.
[installed.freeze.txt](installed.freeze.txt) records the tested
image's environment. The build installs from
[requirements.txt](requirements.txt) and builds native packages
inside the image.

`CUDA_ARCH_LIST=8.6` targets the RTX 3090. Use an explicit build argument
when building for a different GPU architecture. Building takes time/disk space;
GPU availability is checked at runtime, not during Docker build.

## Required runtime assets

The commands in this section mount the inputs for the MiA validation workflow.
The Dockerfile builds from OFERA's bundled FateAvatar source. A separate
FateAvatar directory is useful only as a source of local weights and 3DDFA
assets.

Read [PREREQUISITES.md](PREREQUISITES.md) before building/running. It records
the exact INSTA revision/export patch, asset layout, processed tracker input,
Windows transfer and the separate baseline needed by the comparison server.
Inside the container, run `python docker/check_inputs.py` before training.

Code installation does not grant or bundle dataset/model access. Obtain original
FateAvatar/FLAME/SphereHead/GFPGAN and 3DDFA assets through their original channels.
Mount the input assets read-only.
INSTA must also have its RVM and face-parsing pretrained files.

```bash
export OFERA_REPO="$PWD"
export FATE_ASSETS=/absolute/path/to/fateavatar-assets
export INSTA_REPO=/absolute/path/to/prepared-INSTA
export TRACKER_INPUT=/absolute/path/to/tracker-output
export GPU_DEVICE=0

docker run --rm --name ofera-avatar-training --gpus "device=$GPU_DEVICE" \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  -v "$OFERA_REPO:/work" \
  -v "$TRACKER_INPUT:/input:ro" \
  -v "$INSTA_REPO:/insta:ro" \
  -v "$FATE_ASSETS/weights:/work/FateAvatar/weights:ro" \
  -v "$FATE_ASSETS/weights:/opt/ofera-training/FateAvatar/weights:ro" \
  -v "$FATE_ASSETS/submodules/3DDFA_V2/configs:/opt/ofera-training/FateAvatar/submodules/3DDFA_V2/configs:ro" \
  -v "$FATE_ASSETS/submodules/3DDFA_V2/weights:/opt/ofera-training/FateAvatar/submodules/3DDFA_V2/weights:ro" \
  -v "$FATE_ASSETS/submodules/3DDFA_V2/FaceBoxes/weights:/opt/ofera-training/FateAvatar/submodules/3DDFA_V2/FaceBoxes/weights:ro" \
  -e OFERA_RUN=/work/runs/mia-01 \
  ofera-training bash docker/validate.sh
```

Set `OFERA_RUN` to a fresh directory under the mounted OFERA checkout at
`/work`. The example stores the outputs under the visible `runs/` folder.
Use a fresh container name each time. Validation starts
from the mounted tracker output. It merges tracker frame files into a new
`checkpoint.npz`, extracts MediaPipe features from the matching PNGs, runs
INSTA preparation, applies released EPM parameters to the prepared dataset,
and runs MiA mono, pseudo and full-head training followed by headless OFERA
inference. Any old `checkpoint.npz` or `checkpoint_mlp.npz` under the source
directory can stay there. Neither is an input to this run.

To also test EPM training, add `-e WITH_EPM_TRAINING=1` to the Docker command
before the image name. This runs three epochs and a held-out reload check.
MiA uses the released EPM in either case.

The EPM validation split is chronological 80/10/10 within one subject. It is only an
integration test, not a subject-disjoint or paper benchmark. Training statistics
are computed from training frames only; frame IDs and split membership are saved.
The new EPM checkpoint is kept separate from released weights. MiA retains the
released EPM to keep the established avatar pipeline unchanged.

Build logs, installation freeze, EPM configuration/test metrics and MiA stage
logs must be retained with the output. No runtime pip installs should be needed
once the image passes the complete validation. The validation script records the observed result in the run directory.

Build-time CUDA availability warnings are expected without an attached GPU;
runtime validation explicitly requires one assigned CUDA GPU. MediaPipe uses
CPU/XNNPACK for extraction and may log an EGL/GPU-service warning. The checks
must still complete successfully. Model-weight downloads (e.g. torchvision)
are distinct from Python package installation and may occur on first execution.

## Train an avatar from prepared INSTA data

Use the same mounts and image as above, with `bash` in place of
`bash docker/validate.sh` and `-it` after `docker run`.
Run the following inside the container. Point `DATASET` to your prepared INSTA
subject containing `transforms_train.json`, `transforms_test.json`, and `flame/`.

```bash
cd /work
export DATASET=/work/runs/subject-01/dataset
export AVATAR_RUN=/work/runs/subject-01/baseline-training
export FATE_RUNTIME=/opt/ofera-training/FateAvatar

python -m ofera.train_avatar \
  --fate-root "$FATE_RUNTIME" --config "$FATE_RUNTIME/config/fateavatar.yaml" \
  --data "$DATASET" --workspace "$AVATAR_RUN" --name subject-baseline \
  --dataset-type insta --stages mono pseudo full
```

For the baseline, use the original tracker FLAME coefficients. For MiA,
use a separate INSTA dataset copy with EPM expression, jaw and eye parameters.
See [avatar training](../README.md#avatar-training). Use a fresh workspace for
each condition. The resulting workspace holds the identity, full-head checkpoint
and stage logs.

## Offline evaluation

Start inside the OFERA image, using an absolute `EVAL_RUN` that contains
`checkpoint.npz` and `features.npz` from the same ordered tracker frames. The
full MiA validation above generates both archives.

```bash
export EVAL_RUN=/work/runs/mia-01
python -m ofera.evaluation.predict --method epm --device cuda \
  --features "$EVAL_RUN/features.npz" --reference "$EVAL_RUN/checkpoint.npz" \
  --weights weights/mlp --output "$EVAL_RUN/checkpoint_mp.npz"
python -m ofera.evaluation.predict --method matrix \
  --features "$EVAL_RUN/features.npz" --reference "$EVAL_RUN/checkpoint.npz" \
  --matrix weights/mat_final.npy --output "$EVAL_RUN/checkpoint_mat.npz"
python -m ofera.evaluation.predict --method linear \
  --features "$EVAL_RUN/features.npz" --reference "$EVAL_RUN/checkpoint.npz" \
  --linear-weights weights/linear --output "$EVAL_RUN/checkpoint_linear.npz"
```

For geometry, use the prepared metrical-tracker Python environment and CUDA
device. The geometry command resolves tracker asset paths inside `--tracker-root`.
Set `OFERA_REPO` to the OFERA checkout as seen from that environment and
`EVAL_RUN` to the same results directory as seen from that environment. Use a
tracker config for the reference subject and set its `save_folder` to a writable
location under `EVAL_RUN`.

```bash
export OFERA_REPO=/absolute/path/to/OFERA
export EVAL_RUN=/absolute/path/to/OFERA/runs/mia-01
export TRACKER_REPO=/absolute/path/to/metrical-tracker
export TRACKER_CFG=/absolute/path/to/tracker-subject.yml

cd "$OFERA_REPO"
for suffix in '' _mp _mat _linear; do
  python -m ofera.evaluation.geometry \
    --tracker-root "$TRACKER_REPO" --cfg "$TRACKER_CFG" \
    --checkpoint "$EVAL_RUN/checkpoint${suffix}.npz" \
    --output "$EVAL_RUN/checkpoint_vfl${suffix}.npz"
done
python -m ofera.evaluation.metrics --root "$EVAL_RUN"
```

The metrics command writes `eval_quan_vfl/param_and_vertex_stats.json` in
`EVAL_RUN`. A method needs both its parameter and geometry archives.
