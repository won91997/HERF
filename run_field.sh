#!/usr/bin/env bash
# Field experiments (FAN-10000m). The field data are not public; the scripts are released so that
# the procedure can be checked and applied to other surveys with the same layout:
#   $FIELD_DATA/seismic_full/seismic<k>.npy  (500 x 5 x 3000 x 256)
#   $FIELD_DATA/vmodel_full/vmodel<k>.npy    (500 x 256 x 256)
#   $FIELD_DATA/sample_inline.npy, split_by_inline.npy
#
#   FIELD_DATA=... FIELD_SPLIT_CONFIG=split.json WORK=/results/herf_field ./run_field.sh [step]
#
# Steps: split experts export fixed fusion test analysis all (default: all).
set -euo pipefail
cd "$(dirname "$0")"
: "${FIELD_DATA:?}" "${WORK:?}"
NGPU=${NGPU:-8}
SPLIT=$WORK/split/split_five_way.npy
EXPERTS=(inversionnet256 aba256 tdmf256 ddnet70_256 futefwi256)
SEEDS=(20260922 20260923 20260924)
PY=python
step=${1:-all}
run() { [[ $step == all || $step == "$1" ]]; }

if run split; then
  : "${FIELD_SPLIT_CONFIG:?}"
  $PY scripts/field/make_split.py --data-root "$FIELD_DATA" --config "$FIELD_SPLIT_CONFIG" --out-dir "$WORK/split"
fi

if run experts; then
  for m in "${EXPERTS[@]}"; do
    seed=20261105; [[ $m == inversionnet256 ]] && seed=20261110
    torchrun --standalone --nproc_per_node="$NGPU" scripts/field/train_expert.py --model "$m" --seed "$seed" \
      --data-root "$FIELD_DATA" --split-file "$SPLIT" --out-dir "$WORK/experts/$m"
  done
fi

if run export; then
  for m in "${EXPERTS[@]}"; do
    $PY scripts/field/fuse.py export --work "$WORK" --model "$m" --checkpoint "$WORK/experts/$m/best_mae.pth" \
      --data-root "$FIELD_DATA" --split-file "$SPLIT"
  done
fi

if run fixed; then
  $PY scripts/field/fuse.py baselines --work "$WORK" --set five
  $PY scripts/field/fuse.py baselines --work "$WORK" --set three
fi

if run fusion; then  # HERF (five and three experts), single-expert correction, pixel-wise gating
  for method in herf5 herf3 sec gate5; do
    for s in "${SEEDS[@]}"; do
      $PY scripts/field/fuse.py train --work "$WORK" --method "$method" --seed "$s"
    done
  done
fi

if run test; then
  $PY scripts/field/fuse.py test --work "$WORK"
fi

if run analysis; then
  $PY scripts/field/fuse.py diversity --work "$WORK"
  $PY scripts/field/fuse.py hull --work "$WORK"
fi
echo "done: $step"
