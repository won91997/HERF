# HERF: Prediction-Level Fusion of DL-FWI Networks

Code for the paper *Prediction-Level Fusion of Deep-Learning Full Waveform Inversion Networks: Where the Gain Comes From and When It Pays Off* (IEEE TGRS, under review).

HERF (heterogeneous expert residual fusion) combines independently trained, frozen DL-FWI networks. A small U-Net (1.63 M parameters, about 1.5% of a five-expert pipeline) learns a bounded residual that corrects the mean of their predictions:

$$\hat{\mathbf m} = \bar{\mathbf m} + \tanh\big(f_\theta([\mathbf m_1,\dots,\mathbf m_K,\bar{\mathbf m},\mathbf s])\big)$$

Here $\bar{\mathbf m}$ and $\mathbf s$ are the pixel-wise mean and standard deviation of the $K$ expert predictions. The last layer starts at zero, so training starts from the plain mean. The fusion network is trained only on predictions the experts have not fitted (a five-way, leakage-free split). Adding or replacing an expert therefore only requires retraining the fusion network, which takes about 10 min on one GPU.

## Layout

```
herf/                 the method
  fusion.py           FusionUNet (HERF), GateUNet (pixel-wise gating), cached-prediction dataset
  metrics.py          MAE, MSE, SSIM, PSNR, gradient and boundary errors on normalized models
  combine.py          weighted mean on the simplex and linear stacking, fitted on fusion-train
  diversity.py        error correlation, pixel oracle, best-expert share (measurable before fusion)
  hull.py             share of pixels whose reference lies outside the range of the experts
  stats.py            sample, file-block and inline bootstrap tests
  experts.py          the five OpenFWI experts and the OpenFWI reader
scripts/synthetic/    CurveFaultB and FlatFaultB experiments
scripts/field/        field experiments (experts adapted to 3000 x 256 gathers and 256 x 256 models)
splits/               the leakage-free CurveFaultB split and the FlatFaultB file list used in the paper
run_synthetic.sh      all synthetic experiments, step by step
run_field.sh          all field experiments, step by step
third_party/setup.sh  fetches the experts' released code at the versions used in the paper
docker/Dockerfile     environment (PyTorch 2.4.1, CUDA 12.1)
```

## Setup

```bash
bash third_party/setup.sh            # InversionNet, ABA-FWI 2.0 (with DDNet70), FuTE-FWI, TDMF-FWI
docker build -f docker/Dockerfile -t herf .   # or: pip install -r requirements.txt
```

The expert networks are the authors' released code and are not redistributed here. Please also cite their papers: InversionNet (OpenFWI), DDNet70, ABA-FWI, FuTE-FWI and TDMF-FWI.

## Data

- **CurveFaultB** and **FlatFaultB** come from OpenFWI (https://openfwi-lanl.github.io). `splits/curvefaultb_split.csv` assigns every data file (500 samples) to one of five parts:

  | Part | Files | Samples | Used to |
  |---|---|---|---|
  | expert-train | 60 | 30,000 | train the experts |
  | expert-val | 12 | 6,000 | select expert checkpoints |
  | fusion-train | 18 | 9,000 | train fusion networks and fit the fixed combinations |
  | fusion-val | 6 | 3,000 | select fusion checkpoints |
  | test | 12 | 6,000 | final evaluation |

  FlatFaultB (`splits/flatfaultb_external.csv`, 6,000 samples) is never used for training or selection.
- **FAN-10000m** (field data) is not public. `scripts/field/` documents the procedure and applies to other surveys with the layout described in `run_field.sh`.

## Running

```bash
CF_DATA=/data/CurveFaultB FF_DATA=/data/FlatFaultB WORK=/results/herf ./run_synthetic.sh
```

Each step can also be run on its own: `experts members export fixed fusion gate evaluate stats noise`. Expert training uses 8 GPUs and takes a few hours per expert on Tesla T4 GPUs. All later steps run on one GPU from the cached predictions.

The core of the method is a single call on the cached predictions:

```bash
python scripts/synthetic/train_fusion.py --pred-root $WORK/pred/cf --out-dir $WORK/fusion/herf/seed20260922 \
    --experts inversionnet aba_fwi ddnet70 futefwi_adapted tdmf_fwi --seed 20260922 --skip-test
```

The default settings are those of the paper: residual form with mean and standard deviation channels, base width 32, AdamW with learning rate 1e-3 and weight decay 1e-4, cosine schedule, batch 128, at most 200 epochs, patience 30 on fusion-val, and mixed precision. Single-expert correction and the homogeneous ensembles use the same script with a different `--experts` list.

To judge whether fusion will pay off before training anything, run `scripts/synthetic/diversity.py` on fusion-val. Lower error correlation and a lower pixel-oracle ratio leave more room for a learned correction.

## Where each result comes from

| Paper | Script (step of `run_synthetic.sh` / `run_field.sh`) |
|---|---|
| Table II (sizes, latency) | `benchmark_inference.py` (evaluate) |
| Table III, Fig. 4 (main results) | `fixed_combinations.py`, `evaluate_fusion.py`, `train_gate.py`, `evaluate_lpips.py`, `paired_bootstrap.py` (fixed, evaluate, gate, stats) |
| Fig. 2 (depth zones) | `noise_robustness.py`, clean condition (noise) |
| Table IV (ablations) | `train_fusion.py --fusion-mode` / expert subsets (fusion) |
| Table V, Fig. 5 (member sets) | `train_fusion.py` with the `homog5`, `homog9`, `combined9` lists (members, fusion, evaluate) |
| Fig. 7 (diversity) | `diversity.py` (stats); `fuse.py diversity` |
| Fig. 8 (noise) | `export_predictions.py --snr-db`, `noise_robustness.py` (noise) |
| Table VI | `scripts/field/fuse.py` (`run_field.sh`) |
| Outside-range analysis | `hull_analysis.py` (stats); `fuse.py hull` |

Seeds: the fusion networks use 20260922, 20260923 and 20260924; the extra TDMF-FWI networks use 20261126–20261129 and 20261201–20261204; the bootstrap tests use 10,000 draws.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The third-party expert code fetched by `third_party/setup.sh` keeps its own terms.
