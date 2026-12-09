#!/usr/bin/env bash
# Run inside the clean training image. External inputs/assets are read-only.
set -euo pipefail
cd /work
: "${OFERA_RUN:?Set a fresh output directory below /work}"
case "${WITH_EPM_TRAINING:-0}" in 0|1) ;; *) echo 'WITH_EPM_TRAINING must be 0 or 1' >&2; exit 2;; esac
OFERA_RUN="$(realpath -m -- "$OFERA_RUN")"
case "$OFERA_RUN" in /work/*) ;; *) echo 'Output must be inside /work' >&2; exit 2;; esac
python docker/check_inputs.py
test ! -e "$OFERA_RUN"
mkdir -p -- "$(dirname -- "$OFERA_RUN")"
mkdir -- "$OFERA_RUN"
exec > >(tee "$OFERA_RUN/validation.log") 2>&1
python -m pip check
python -m pip freeze > "$OFERA_RUN/installed.freeze.txt"
python -c 'import sys,torch; print(sys.version,torch.__version__,torch.version.cuda); assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0))'
sha256sum weights/mlp/best_mlp_model.pth weights/mlp/stats.npz weights/linear_meta_to_mediapipe.pkl > "$OFERA_RUN/released-weights.sha256"
python -m ofera.data.merge_tracker --frames /input/checkpoint --output "$OFERA_RUN/checkpoint.npz"
python -m ofera.data.preprocess --images /input/input --landmarker weights/face_landmarker_v2_with_blendshapes.task --output "$OFERA_RUN/features.npz"
if [[ "${WITH_EPM_TRAINING:-0}" == 1 ]]; then
  python -m ofera.data.paired_dataset --features "$OFERA_RUN/features.npz" --reference "$OFERA_RUN/checkpoint.npz" --output "$OFERA_RUN/epm-pairs.npz"
  python -m ofera.epm.train --paired-npz "$OFERA_RUN/epm-pairs.npz" --output_path "$OFERA_RUN/epm-training" --num_epoch 3 --batch_size 128 --num_workers 0 --seed 42
  EPM_TRAINED="$(find "$OFERA_RUN/epm-training" -mindepth 1 -maxdepth 1 -type d | sort | tail -1)"
  python -m ofera.epm.check_epm --weights "$EPM_TRAINED" --device cuda
fi
python -m ofera.check_components
cd /insta/scripts
python transforms.py -i /input -o "$OFERA_RUN/dataset" -t 100
cd /insta/scripts/dependencies/RobustVideoMatting
python inference.py --variant resnet50 --checkpoint model/rvm_resnet50.pth --device cuda:0 --input-source "$OFERA_RUN/dataset/background" --output-type png_sequence --output-composition "$OFERA_RUN/dataset/matted" --num-workers 4
cd /insta/scripts/dependencies/face-parsing.PyTorch
python test.py --actor "$OFERA_RUN/dataset"
cd /insta/scripts
python simplification.py -i "$OFERA_RUN/dataset"
python postprocess.py -i "$OFERA_RUN/dataset"
cd /work
python -m ofera.mia --input "$OFERA_RUN/features.npz" --weights weights/mlp --device cuda --output "$OFERA_RUN/epm-parameters" --apply-to-dataset "$OFERA_RUN/dataset"
python -m ofera.train_avatar --fate-root /opt/ofera-training/FateAvatar --data "$OFERA_RUN/dataset" --workspace "$OFERA_RUN/mia-training" --config /opt/ofera-training/FateAvatar/config/fateavatar.yaml --name ofera_mia_validation
python -m ofera.runtime.check_runtime --workspace "$OFERA_RUN/mia-training"
sha256sum "$OFERA_RUN/mia-training/checkpoints_fullhead/fullhead.pth" > "$OFERA_RUN/fullhead.sha256"
sha256sum -c "$OFERA_RUN/released-weights.sha256"
echo 'PASS: tracker output -> INSTA -> released EPM parameters -> complete MiA -> runtime'
