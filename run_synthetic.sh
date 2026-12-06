#!/usr/bin/env bash
# All synthetic experiments of the paper (CurveFaultB and the external FlatFaultB set).
#
#   CF_DATA=/data/OpenFWI/CurveFaultB FF_DATA=/data/OpenFWI/FlatFaultB WORK=/results/herf ./run_synthetic.sh [step]
#
# Steps: experts members export fixed fusion gate evaluate stats noise all (default: all).
# Expert training uses 8 GPUs (about 3 h per expert on Tesla T4); the fusion steps need one GPU.
set -euo pipefail
cd "$(dirname "$0")"
: "${CF_DATA:?set CF_DATA to the CurveFaultB folder}" "${FF_DATA:?set FF_DATA to the FlatFaultB folder}" "${WORK:?set WORK}"
NGPU=${NGPU:-8}
CF_SPLIT=splits/curvefaultb_split.csv
FF_SPLIT=splits/flatfaultb_external.csv
EXPERTS=(inversionnet aba_fwi ddnet70 futefwi_adapted tdmf_fwi)
SEEDS=(20260922 20260923 20260924)
MEMBER_SEEDS=([1]=20261126 [2]=20261127 [3]=20261128 [4]=20261129 [5]=20261201 [6]=20261202 [7]=20261203 [8]=20261204)
CF=$WORK/pred/cf          # cached predictions: <split>/<name>_pred_norm.npy
FF=$WORK/pred/ff
PY=python
step=${1:-all}
run() { [[ $step == all || $step == "$1" ]]; }

if run experts; then  # Stage 1: the five experts
  for m in "${EXPERTS[@]}"; do
    extra=(); [[ $m == futefwi_adapted ]] && extra=(--batch-size 1 --grad-accum-steps 8)
    torchrun --standalone --nproc_per_node="$NGPU" scripts/synthetic/train_expert.py --model "$m" \
      --data-root "$CF_DATA" --index-csv "$CF_SPLIT" --out-dir "$WORK/experts" "${extra[@]}"
  done
fi

if run members; then  # eight more TDMF-FWI networks for the homogeneous ensembles
  for k in "${!MEMBER_SEEDS[@]}"; do
    torchrun --standalone --nproc_per_node="$NGPU" scripts/synthetic/train_expert.py --model tdmf_fwi \
      --seed "${MEMBER_SEEDS[$k]}" --data-root "$CF_DATA" --index-csv "$CF_SPLIT" --out-dir "$WORK/members/m$k"
  done
fi

if run export; then  # Stage 2: cache the frozen predictions
  for m in "${EXPERTS[@]}"; do
    ck=$WORK/experts/$m/best_val_mae.pth
    $PY scripts/synthetic/export_predictions.py --model "$m" --checkpoint "$ck" --data-root "$CF_DATA" \
      --index-csv "$CF_SPLIT" --out-dir "$CF" --amp --save-targets
    $PY scripts/synthetic/export_predictions.py --model "$m" --checkpoint "$ck" --data-root "$FF_DATA" \
      --index-csv "$FF_SPLIT" --out-dir "$FF" --splits external_test --amp --save-targets
  done
  for k in "${!MEMBER_SEEDS[@]}"; do
    ck=$WORK/members/m$k/tdmf_fwi/best_val_mae.pth
    $PY scripts/synthetic/export_predictions.py --model tdmf_fwi --name "tdmf_m$k" --checkpoint "$ck" \
      --data-root "$CF_DATA" --index-csv "$CF_SPLIT" --out-dir "$CF" --amp
    $PY scripts/synthetic/export_predictions.py --model tdmf_fwi --name "tdmf_m$k" --checkpoint "$ck" \
      --data-root "$FF_DATA" --index-csv "$FF_SPLIT" --out-dir "$FF" --splits external_test --amp
  done
  for d in "$CF"/fusion_train "$CF"/fusion_val "$CF"/test "$FF"/external_test; do  # member 0 is the TDMF-FWI expert
    ln -sfn tdmf_fwi_pred_norm.npy "$d/tdmf_m0_pred_norm.npy"
  done
fi

if run fixed; then  # fixed combinations, fitted on fusion-train
  $PY scripts/synthetic/fixed_combinations.py --pred-root "$CF" --experts "${EXPERTS[@]}" --out "$WORK/fixed/cf_fusion_val.json"
  $PY scripts/synthetic/fixed_combinations.py --pred-root "$CF" --experts "${EXPERTS[@]}" --eval-split test --out "$WORK/fixed/cf_test.json"
  $PY scripts/synthetic/fixed_combinations.py --pred-root "$FF" --fit-root "$CF" --experts "${EXPERTS[@]}" \
    --eval-split external_test --out "$WORK/fixed/ff_test.json"
fi

declare -A SETS=(  # learned combinations: name -> input networks
  [herf]="inversionnet aba_fwi ddnet70 futefwi_adapted tdmf_fwi"
  [sec]="tdmf_fwi tdmf_fwi tdmf_fwi tdmf_fwi tdmf_fwi"
  [homog5]="tdmf_m0 tdmf_m1 tdmf_m2 tdmf_m3 tdmf_m4"
  [homog9]="tdmf_m0 tdmf_m1 tdmf_m2 tdmf_m3 tdmf_m4 tdmf_m5 tdmf_m6 tdmf_m7 tdmf_m8"
  [combined9]="inversionnet aba_fwi ddnet70 futefwi_adapted tdmf_fwi tdmf_m1 tdmf_m2 tdmf_m3 tdmf_m4"
)

if run fusion; then  # Stage 3: fusion networks (fusion-train / fusion-val only)
  for name in "${!SETS[@]}"; do
    for s in "${SEEDS[@]}"; do
      # shellcheck disable=SC2086
      $PY scripts/synthetic/train_fusion.py --pred-root "$CF" --experts ${SETS[$name]} --seed "$s" \
        --out-dir "$WORK/fusion/$name/seed$s" --skip-test
    done
  done
  for mode in direct direct_mean_std; do  # input ablations (Table IV); expert subsets work the same way
    for s in "${SEEDS[@]}"; do
      $PY scripts/synthetic/train_fusion.py --pred-root "$CF" --fusion-mode "$mode" --seed "$s" \
        --out-dir "$WORK/fusion/ablation_$mode/seed$s" --skip-test
    done
  done
fi

if run gate; then  # pixel-wise gating, evaluated once after selection
  for s in "${SEEDS[@]}"; do
    $PY scripts/synthetic/train_gate.py --seed "$s" --cf-root "$CF" --ff-root "$FF" --out "$WORK/fusion/gate/seed$s"
  done
fi

if run evaluate; then  # test sets, read once after all selection is done
  for name in "${!SETS[@]}"; do
    for s in "${SEEDS[@]}"; do
      ck=$WORK/fusion/$name/seed$s/best_val_mae.pth
      $PY scripts/synthetic/evaluate_fusion.py --checkpoint "$ck" --pred-root "$CF" --split test \
        --out "$WORK/eval/cf/${name}_seed$s.json" --prediction-out "$WORK/eval/cf/${name}_seed$s.npy"
      $PY scripts/synthetic/evaluate_fusion.py --checkpoint "$ck" --pred-root "$FF" --split external_test \
        --out "$WORK/eval/ff/${name}_seed$s.json" --prediction-out "$WORK/eval/ff/${name}_seed$s.npy"
    done
  done
  $PY scripts/synthetic/benchmark_inference.py --fusion-checkpoint "$WORK/fusion/herf/seed${SEEDS[0]}/best_val_mae.pth" \
    $(for m in "${EXPERTS[@]}"; do echo --checkpoint "$m:$WORK/experts/$m/best_val_mae.pth"; done) --out "$WORK/eval/benchmark.json"
fi

if run stats; then  # paired tests, LPIPS, diversity, range analysis
  for ds in cf ff; do
    root=$CF; split=test; gate=cf_test_pred.npy
    [[ $ds == ff ]] && { root=$FF; split=external_test; gate=ff_external_pred.npy; }
    herf=(); sec=(); gates=()
    for s in "${SEEDS[@]}"; do
      herf+=(--a "$WORK/eval/$ds/herf_seed$s.npy"); sec+=(--b "$WORK/eval/$ds/sec_seed$s.npy")
      gates+=(--b "$WORK/fusion/gate/seed$s/$gate")
    done
    $PY scripts/synthetic/paired_bootstrap.py --pred-root "$root" --split "$split" "${herf[@]}" \
      --b-weighted "$WORK/fixed/cf_fusion_val.json" --seed 20261105 --out "$WORK/stats/${ds}_herf_vs_weighted.json"
    $PY scripts/synthetic/paired_bootstrap.py --pred-root "$root" --split "$split" "${herf[@]}" "${sec[@]}" \
      --out "$WORK/stats/${ds}_herf_vs_sec.json"
    $PY scripts/synthetic/paired_bootstrap.py --pred-root "$root" --split "$split" "${herf[@]}" "${gates[@]}" \
      --out "$WORK/stats/${ds}_herf_vs_gate.json"
    $PY scripts/synthetic/evaluate_lpips.py --pred-root "$root" --split "$split" --stacking "$WORK/fixed/cf_fusion_val.json" \
      $(for s in "${SEEDS[@]}"; do echo --fusion "herf_seed$s:$WORK/eval/$ds/herf_seed$s.npy" --fusion "sec_seed$s:$WORK/eval/$ds/sec_seed$s.npy"; done) \
      --out "$WORK/stats/${ds}_lpips.json"
    $PY scripts/synthetic/hull_analysis.py --pred-root "$root" --split "$split" \
      $(for s in "${SEEDS[@]}"; do echo --herf "$WORK/eval/$ds/herf_seed$s.npy" --gate "$WORK/fusion/gate/seed$s/$gate"; done) \
      --out "$WORK/stats/${ds}_hull.json"
  done
  for split in fusion_val test; do
    $PY scripts/synthetic/diversity.py --pred-root "$CF" --split "$split" --out "$WORK/stats/cf_diversity_${split}_all5.json"
    $PY scripts/synthetic/diversity.py --pred-root "$CF" --split "$split" --experts inversionnet aba_fwi tdmf_fwi \
      --out "$WORK/stats/cf_diversity_${split}_shared3.json"
    $PY scripts/synthetic/diversity.py --pred-root "$CF" --split "$split" --experts tdmf_m0 tdmf_m1 tdmf_m2 tdmf_m3 tdmf_m4 \
      --out "$WORK/stats/cf_diversity_${split}_homog5.json"
  done
fi

if run noise; then  # frozen models on noisy CurveFaultB test gathers
  conds=(--condition "clean:$CF/test:$WORK/noise/clean")
  mkdir -p "$WORK/noise/clean"
  for s in "${SEEDS[@]}"; do
    ln -sfn "$WORK/eval/cf/herf_seed$s.npy" "$WORK/noise/clean/herf_seed$s.npy"
    ln -sfn "$WORK/eval/cf/sec_seed$s.npy" "$WORK/noise/clean/sec_seed$s.npy"
  done
  for snr in 20 10 5; do
    d=$WORK/noise/snr$snr
    for m in "${EXPERTS[@]}"; do
      $PY scripts/synthetic/export_predictions.py --model "$m" --checkpoint "$WORK/experts/$m/best_val_mae.pth" \
        --data-root "$CF_DATA" --index-csv "$CF_SPLIT" --out-dir "$d" --splits test --amp --save-targets --snr-db "$snr"
    done
    for name in herf sec; do
      for s in "${SEEDS[@]}"; do
        $PY scripts/synthetic/evaluate_fusion.py --checkpoint "$WORK/fusion/$name/seed$s/best_val_mae.pth" \
          --pred-root "$d" --split test --out "$d/fusion/${name}_seed$s.json" --prediction-out "$d/fusion/${name}_seed$s.npy"
      done
    done
    conds+=(--condition "snr$snr:$d/test:$d/fusion")
  done
  $PY scripts/synthetic/noise_robustness.py "${conds[@]}" --stacking "$WORK/fixed/cf_fusion_val.json" --out "$WORK/noise/summary.json"
fi
echo "done: $step"
