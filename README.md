# AstroCleaner V2

**Edge-optimized satellite image denoising with a lightweight Mobile U-Net, INT8-quantized for real-time inference on CPU.**

AstroCleaner V2 is the edge-deployment version of [AstroCleaner](https://github.com/eerdemYlmzz/TUA-HACKATHON-2026), a U-Net based satellite image denoiser developed with [@eerdemYlmzz](https://github.com/eerdemYlmzz) for TUA Hackathon 2026. V1 focused on denoising quality. V2 asks a different question: **how small and fast can the model get while keeping its quality?** The target is on-board and edge processing for satellite and aerial imagery, where memory, power and latency budgets are tight.

| | FP32 | **INT8 (XNNPACK, ExecuTorch)** |
|---|---|---|
| Model size | 16.31 MB | **4.23 MB** |
| PSNR | 33.86 dB | **33.61 dB** |
| SSIM | 0.9406 | **0.9317** |
| Mean latency (CPU, batch 1, 64×64) | 16.76 ms | **4.60 ms** |
| Throughput | 59.7 FPS | **217 FPS** |
| Peak RAM delta | 177 MB | **55 MB** |

> INT8 is ~3.9× smaller and ~3.6× faster than FP32, for a 0.25 dB PSNR and 0.009 SSIM drop. Numbers come from `test_results/astrocleaner_benchmark_test`. See [Benchmark methodology](#benchmark-methodology) before comparing them with other hardware.

---

## Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Results](#results)
- [Qualitative results](#qualitative-results)
- [Data and degradation model](#data-and-degradation-model)
- [Training objective](#training-objective)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Benchmark methodology](#benchmark-methodology)
- [Limitations and findings](#limitations-and-findings)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

---

## Highlights

- **Mobile U-Net**: depthwise-separable encoder and decoder built from MobileNetV2-style inverted residual blocks, in place of the standard double-convolution U-Net.
- **Full INT8 pipeline**: PT2E post-training quantization (per-channel symmetric, XNNPACK quantizer) exported to `.pt2` for evaluation and `.pte` for ExecuTorch deployment.
- **Edge-oriented benchmarking**: latency percentiles (P50/P95/P99), jitter, FPS, model size and peak RAM, not just PSNR/SSIM.
- **Config-driven**: every model, noise setting and run is defined in `config.yaml`. Models are addressed by name (`unet_depth_3`, `mobile_unet_depth_3`, `astrocleaner_v2`, ...).
- **Reproducible**: experiments are tracked in MLflow, the benchmark dataset is versioned on Kaggle, and pretrained weights are pinned by Hugging Face commit.
- **Dynamic noise training**: fresh, randomized degradations every epoch, so the model does not memorize a fixed noise set.

---

## Architecture

Both families share the same overall layout: a 64-channel input stem, three downsampling stages (64 → 128 → 256 → 512 channels, 64×64 → 8×8), a symmetric decoder with skip connections, and a 1×1 conv + sigmoid output head. Input and output are both `(1, 3, 64, 64)`.

| | Baseline U-Net (`FlexibleUNet`) | **Mobile U-Net (`CustomMobileUNet`)** |
|---|---|---|
| Stem | DoubleConv (3×3 conv + BN + ReLU, ×2) | DoubleConv (same) |
| Encoder block | DoubleConv | 2 × InvertedResidual (expand ratio 4: 1×1 expand → 3×3 depthwise → 1×1 linear projection) |
| Downsampling | MaxPool 2×2 | MaxPool 2×2 |
| Upsampling | ConvTranspose2d | Bilinear Upsample ×2 |
| Decoder block | DoubleConv | LightDecoderConv (1×1 reduce → 3×3 depthwise → 1×1 pointwise) |
| Activations | ReLU | ReLU6, which is more robust under INT8 quantization |
| Skips | Concatenation | Concatenation |

<p align="center">
  <img src="assets/architecture/flexible_unet.png" height="640" alt="Baseline U-Net"/>
  &nbsp;&nbsp;&nbsp;
  <img src="assets/architecture/custom_mobile_unet.png" height="640" alt="Mobile U-Net"/>
</p>
<p align="center"><em>Left: baseline U-Net (depth 3). Right: Mobile U-Net (depth 3), the architecture behind AstroCleaner V2.</em></p>

The released model `astrocleaner_v2` is `mobile_unet` with `depth: 3`, `kernel_size: 3`, `start_features: 64`, trained with dynamic noise.

---

## Results

All metrics are measured on the held-out Kaggle benchmark set (a fixed noisy/clean EuroSAT test split) with identical test and benchmark parameters for every model. Latency is for single-image (batch 1) inference on a 64×64 RGB input.

Results are split into two groups with **different training protocols**, so they are reported separately:

| Group | Models | Training |
|---|---|---|
| **AstroCleaner test** | `astrocleaner_v2` (Mobile U-Net, depth 3) | 75 epochs, dynamic noise |
| **Architecture study** (design rationale) | U-Net / Mobile U-Net, depth 3 and 4 | 50 epochs, fixed Kaggle noise set |

The architecture study exists to justify one decision: **why `astrocleaner_v2` is a Mobile U-Net of depth 3**. In short: the Mobile U-Net holds up far better than the standard U-Net under INT8 quantization while being the smallest and fastest, and going deeper than 3 levels adds size and latency for almost no quality gain.

### Final model

| Model | Size (MB) | PSNR (dB) | SSIM | Mean latency (ms) | P95 (ms) | P99 (ms) | Jitter (ms) | FPS | Peak RAM Δ (MB) |
|---|---|---|---|---|---|---|---|---|---|
| AstroCleaner V2 (FP32) | 16.31 | 33.86 | 0.9406 | 16.76 ± 0.19 | 17.31 | 17.53 | 0.19 | 59.7 | 177.1 |
| **AstroCleaner V2 (INT8)** | **4.23** | 33.61 | 0.9317 | **4.60 ± 0.25** | 4.99 | 5.22 | 0.25 | **217.4** | **55.0** |

<p align="center"><img src="assets/benchmarks/astrocleaner_benchmark_test/benchmark_comparison.png" width="900" alt="AstroCleaner V2 FP32 vs INT8"/></p>

`astrocleaner_v2` has exactly the same architecture (and therefore the same 16.31 MB / 4.23 MB size) as *Mobile U-Net depth 3* in the comparisons below. The FP32 gain over it (**+0.66 dB PSNR, +0.005 SSIM**) therefore comes from the training protocol (longer training with dynamic noise), not from the architecture. With it, the Mobile U-Net comes within 0.03 dB PSNR of the 29.40 MB U-Net depth 3, although that U-Net was trained under the shorter fixed-noise protocol.

### Why Mobile U-Net? U-Net vs Mobile U-Net (depth 3)

All models in this and the following comparison tables share one training protocol (50 epochs, fixed Kaggle noise set), so differences here reflect architecture, depth and precision only.

| Model | Size (MB) | PSNR (dB) | SSIM | Mean latency (ms) | FPS | Peak RAM Δ (MB) |
|---|---|---|---|---|---|---|
| U-Net (FP32) | 29.40 | **33.89** | **0.9410** | 19.00 | 52.6 | 192.7 |
| Mobile U-Net (FP32) | 16.31 | 33.20 | 0.9355 | 17.44 | 57.3 | 177.6 |
| U-Net (INT8) | 7.40 | 32.72 | 0.8884 | 8.29 | 120.6 | 57.0 |
| **Mobile U-Net (INT8)** | **4.23** | 32.89 | **0.9288** | **4.02** | **248.8** | **55.0** |

<p align="center"><img src="assets/benchmarks/overall_models_comparison/benchmark_comparison.png" width="900" alt="Overall comparison"/></p>

### Why depth 3? Ablations

**Quantization robustness** (the main reason for the Mobile U-Net). Quantizing the standard U-Net costs **0.052 SSIM** (0.9410 → 0.8884). Quantizing the Mobile U-Net costs only **0.007 SSIM** (0.9355 → 0.9288), and the INT8 Mobile U-Net ends up *better* than the INT8 U-Net in both PSNR and SSIM while being smaller and about 2× faster.

| Model | Precision | Size (MB) | PSNR | SSIM | Latency (ms) |
|---|---|---|---|---|---|
| U-Net D3 | FP32 | 29.40 | 33.89 | 0.9410 | 17.56 |
| U-Net D3 | INT8 | 7.40 | 32.72 | 0.8884 | 8.62 |
| Mobile U-Net D3 | FP32 | 16.31 | 33.20 | 0.9355 | 17.92 |
| Mobile U-Net D3 | INT8 | 4.23 | 32.89 | 0.9288 | 4.01 |

**Depth.** Going from depth 3 to depth 4 buys very little quality for a large cost, which is why depth 3 was chosen.

| Model | Size (MB) | PSNR | SSIM | Latency (ms) | Peak RAM Δ (MB) |
|---|---|---|---|---|---|
| U-Net D3 | 29.40 | 33.89 | 0.9410 | 19.31 | 193.6 |
| U-Net D4 | 118.44 | 34.03 | 0.9426 | 25.95 | 297.0 |
| Mobile U-Net D3 | 16.31 | 33.20 | 0.9355 | 14.07 | 177.1 |
| Mobile U-Net D4 | 64.78 | 33.31 | 0.9354 | 24.48 | 234.5 |

Depth 4 is 4× larger for +0.11 to +0.14 dB PSNR, and for Mobile U-Net there is no SSIM gain at all.

Plots for every comparison are in [`assets/benchmarks/`](assets/benchmarks/).

> **Note on run-to-run variance.** The same model can show different absolute latencies across benchmark invocations (for example, Mobile U-Net FP32 reads 14 to 18 ms across reports) because they were run in separate sessions. Compare models *within* a report. Rankings are consistent across all reports.

---

## Qualitative results

Examples from the Kaggle test set, denoised by the **INT8** `astrocleaner_v2` model (`.pte`, XNNPACK). The images were picked to show a range of degradation types, not ranked by score.

<p align="center"><img src="assets/examples/denoising_examples.png" width="720" alt="Denoising examples"/></p>

The model removes salt-and-pepper noise, row-stripe banding and heavy mixed noise while preserving field boundaries, buildings and road edges.

**Failure cases.** The same model smooths away fine, low-contrast detail when the input is heavily corrupted. Dark, finely textured regions get flattened and thin roads or field lines can disappear. This is the "softness" discussed in [Limitations](#limitations-and-findings).

<p align="center"><img src="assets/examples/failure_cases.png" width="720" alt="Failure cases"/></p>

---

## Data and degradation model

- **Dataset:** [EuroSAT](https://github.com/phelber/EuroSAT) RGB (64×64 Sentinel-2 patches), used as the clean ground truth.
- **Benchmark set:** a fixed, pre-generated noisy/clean pair set published on Kaggle ([`llbeykirbas/eurosat-denoising-benchmark`](https://www.kaggle.com/datasets/llbeykirbas/eurosat-denoising-benchmark)) so that all models are compared on identical inputs.
- **Synthetic satellite degradations**, applied randomly and in combination (`src/preprocessing/noises.py`):

| Degradation | What it simulates | Default probability | Parameter range |
|---|---|---|---|
| Salt & pepper | Dead/hot pixels, bit errors | 0.5 | amount 0.01 to 0.10 |
| Speckle | Multiplicative sensor/radar-like noise | 0.4 | σ 0.05 to 0.20 |
| Row stripe | Line-scanner banding | 0.3 | σ 0.05 to 0.15 |
| Poisson | Photon shot noise | 0.4 | peak 50 to 150 |
| Cosmic ray | Short bright streaks from radiation hits | 0.3 | random 1-px line, up to ~5 px |

An image receives *some* noise with probability `noise_prob` (default 0.80). With `preserve_noise_prob: True` the per-type probabilities are renormalized so that overall clean/noisy proportions match `noise_prob` exactly.

- **Dynamic training** (`dynamic_training: True`): noise is re-sampled every epoch from a seeded generator (`dynamic_seed`) instead of using one fixed noisy copy of the training set. The released model uses this mode.
- **Augmentation** (optional): reflect-padded random flips and rotations.

---

## Training objective

A weighted combination of L1 and SSIM:

```
loss = α · (1 − SSIM(pred, target)) + (1 − α) · L1(pred, target)
```

Configured with `ssim_alpha` and `ssim_sigma` under `combined_loss_params`. All models use `ssim_alpha = 0.5` and `ssim_sigma = 0.8`. Training uses Adam (lr 1e-4, batch size 64).

---

## Installation

```bash
git clone https://github.com/ilbeykirbas/astrocleaner-v2.git
cd astrocleaner-v2

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp config.yaml.example config.yaml  # then edit the <CHANGE_ME> values
```

Requirements: Python 3.12 (developed and tested on 3.12.3), PyTorch 2.14, ExecuTorch 1.5 (for INT8 export/deploy) and a CUDA GPU for training (CPU works for evaluation, quantization and benchmarking). Pinned versions are in [`requirements.txt`](requirements.txt).

To download the benchmark set from Kaggle you also need [Kaggle API credentials](https://www.kaggle.com/docs/api) (`~/.kaggle/kaggle.json`).

> `config.yaml` is git-ignored and uses a custom `!tuple` YAML tag, so it must be loaded with the project's own loader (`src.utils.load_config`), not plain `yaml.safe_load`.

---

## Usage

All scripts are run from the repository root as modules (e.g. `python -m scripts.train_model`).

### 1. Get the data

```bash
# Benchmark set (recommended): downloads from Kaggle
python -m scripts.download_data

# Or build local noisy/clean caches from raw EuroSAT
python -m scripts.create_dataset            # add --force to rebuild, --augment for augmentation
```

### 2. Train

```bash
# Fixed-noise training on the benchmark set
python -m scripts.train_model --model_name mobile_unet_depth_3

# Dynamic-noise training (how astrocleaner_v2 was trained)
python -m scripts.train_model --model_name astrocleaner_v2 --dynamic_training
```

`--model_name` is a key under `models.params` in `config.yaml`. Useful flags: `--dynamic_training`, `--dynamic_seed`, `--augment`, `--data_from_kaggle`, `--save_all_checkpoints`, `--no_plot`.

At the end of training the MLflow `run_id` is printed. Paste it into `mlflow_models` in `config.yaml` to load the model by name later.

### 3. Evaluate

```bash
# FP32:  <model_name>-<version>-fp32      (version: best | latest)
python -m scripts.evaluate_model --model_info astrocleaner_v2-best-fp32

# INT8 (.pt2, dynamic batch):  <model_name>-int8-eval
python -m scripts.evaluate_model --model_info astrocleaner_v2-int8-eval

# Load pretrained weights from Hugging Face instead of MLflow
python -m scripts.evaluate_model --model_info astrocleaner_v2-best-fp32 --model_source hf
```

Model sources: `mlflow` (default), `local`, `hf`. `.pte` deploy models are static batch 1 and cannot be evaluated with batched data loaders; use the `-eval` (`.pt2`) variant.

### 4. Quantize to INT8

```bash
python -m scripts.quantizing --model_info astrocleaner_v2-best --get_ep 
```

Runs PT2E post-training quantization (per-channel symmetric, `XNNPACKQuantizer`) with calibration on 500 samples, then exports:

- `*_xnnpack_int8_eval.pt2`: dynamic-batch exported program, for accuracy evaluation (needs `--get_ep`)
- `*.pte`: static batch-1 ExecuTorch program lowered to XNNPACK, for deployment

> The script automatically retrieves the FP32 version of the model; therefore, you do not need to add "-fp32" to the end of the model info.

### 5. Benchmark

```bash
python -m scripts.benchmarking \
  --test_name astrocleaner_benchmark_test \
  --model1 astrocleaner_v2-best-fp32 \
  --model2 astrocleaner_v2-int8-deploy \
  --plot
```

Compares up to four models (`--model1` to `--model4`) and writes `benchmark_report.md` and, with `--plot`, `benchmark_comparison.png`. Model identifiers: `<name>-<version>-fp32`, `<name>-int8-eval`, `<name>-int8-deploy`.

### Pretrained weights

The FP32 weights and INT8 `.pt2`/`.pte` exports are on Hugging Face at [`ilbeykirbas/astrocleaner-v2`](https://huggingface.co/ilbeykirbas/astrocleaner-v2) (the repo ID and a pinned commit are in `hf_models` in `config.yaml`; use `--model_source hf`).

---

## Configuration

`config.yaml.example` documents every option. The main sections:

| Section | Purpose |
|---|---|
| `data` | Dataset paths, image size, augmentation and noise parameters |
| `models.params` | Named model definitions (`type_name`: `unet` \| `mobile_unet`, `depth`, `kernel_size`, `start_features`) |
| `hf_models` / `mlflow_models` | Where to load pretrained weights from (pinned HF revision / MLflow run ID) |
| `training_params` | Optimizer, LR, batch size, epochs, device, `dynamic_training`, `augment` |
| `combined_loss_params` | `ssim_alpha`, `ssim_sigma`, `data_range` |
| `test_params`, `quant_params`, `benchmark_params` | Per-script settings (batch sizes, calibration samples, warmup/test runs, model source) |
| `tracker_params` | MLflow (SQLite backend) or local tracking |

Add a new architecture variant by adding a named entry under `models.params`. No code changes are needed for new depths or widths.

---

## Project structure

```
astrocleaner-v2/
├── config.yaml.example          # Copy to config.yaml
├── requirements.txt
├── scripts/
│   ├── download_data.py         # Kaggle benchmark download
│   ├── create_dataset.py        # Build cached noisy/clean splits from EuroSAT
│   ├── train_model.py           # Training loop (MLflow/local tracking)
│   ├── evaluate_model.py        # PSNR/SSIM evaluation (FP32, INT8 .pt2, HF)
│   ├── quantizing.py            # PT2E INT8 quantization -> .pt2 / .pte (ExecuTorch)
│   └── benchmarking.py          # Latency / size / RAM benchmarking + plots
├── src/
│   ├── encoder_decoder_models.py  # FlexibleUNet, CustomMobileUNet and their blocks
│   ├── metrics.py               # Combined L1 + SSIM loss
│   ├── dataset.py               # Datasets and dataloaders (cached / Kaggle / dynamic)
│   ├── preprocessing/           # Noise functions and degradation pipeline
│   ├── experiment_tracking.py   # MLflow / local trackers
│   ├── config.py                # Typed config dataclasses
│   └── utils.py                 # Model building/loading, config loading, helpers
├── test_results/                     # Benchmark reports 
└── assets/                      # README figures (architecture, benchmarks)
```

---

## Benchmark methodology

- **Input:** a single `(1, 3, 64, 64)` float tensor, batch size 1.
- **Procedure:** 50 warm-up runs, then 300 timed runs. Timing uses `time.perf_counter_ns()`. Reported are mean ± std, P50/P95/P99, and *jitter* (std of latency).
- **Device:** CPU (`benchmark_params.device: cpu`). INT8 models run through the ExecuTorch runtime with the XNNPACK delegate; FP32 models run in eager PyTorch.
- **Memory:** *Peak RAM Δ* is the maximum process RSS above its baseline during the run, sampled every 5 ms.
- **Model size:** parameter + buffer bytes for FP32, and the exported `.pte` size for INT8.
- **Quality:** PSNR/SSIM on the Kaggle benchmark test split.
- **Test machine:** Acer Nitro AN515-58 laptop, Intel Core i5-12450H (Alder Lake, 8 cores / 12 threads: 4 performance cores with hyper-threading + 4 efficiency cores), Linux Mint 22.3 (Ubuntu 24.04 base), Python 3.12.3, PyTorch 2.14.0, ExecuTorch 1.5.1. Inference runs on CPU only.

Note that the FP32 baseline runs in eager PyTorch while INT8 runs through ExecuTorch/XNNPACK, so the speedup reflects the full deployment pipeline (quantization plus an optimized runtime), not INT8 arithmetic alone. Latency was **not** measured on a target embedded device. Treat the numbers as indicative of relative cost, and re-benchmark on your own hardware.

---

## Limitations and findings

- **Outputs are slightly soft.** Denoised images keep colors and structure but fine edges can look smoothed. Changing the SSIM window sigma had no clear effect on this. Explicit edge-preserving losses (e.g. Sobel) have not been tried yet.
- **Training protocol differs between the final model and the comparison models.** The U-Net and Mobile U-Net models in the ablations were trained for 50 epochs on the fixed Kaggle noise set, while `astrocleaner_v2` was trained for 75 epochs with dynamic noise. All models share the same loss (`ssim_sigma = 0.8`) and are evaluated on the same Kaggle benchmark set with identical test/benchmark parameters. Differences between `astrocleaner_v2` and the ablation rows still mix architecture and training-protocol effects, while the comparisons among the 50-epoch models are like-for-like.
- **Synthetic noise only.** All degradations are simulated on EuroSAT. Performance on real sensor noise, other resolutions (the models are fixed to 64×64 patches), and multispectral bands is untested.
- **Metrics are pixel/structure-based.** PSNR and SSIM do not capture downstream task impact (e.g. detection or classification accuracy on denoised imagery).
- **No on-device numbers yet.** See [Benchmark methodology](#benchmark-methodology).

---

## Roadmap

- [ ] Retrain the baselines with the same protocol (75 epochs, dynamic noise, early stopping) for a fully like-for-like comparison
- [ ] Add early stopping and training callbacks
- [ ] Edge-preserving loss (Sobel / gradient loss) to reduce softness
- [ ] Real-time demo showing ~4 to 5 ms `.pte` inference
- [ ] Benchmarks on actual embedded hardware
- [ ] Larger tiles / arbitrary input size support

---

## Acknowledgements

- Original AstroCleaner (U-Net) built with [@eerdemYlmzz](https://github.com/eerdemYlmzz): [TUA-HACKATHON-2026](https://github.com/eerdemYlmzz/TUA-HACKATHON-2026).
- [EuroSAT](https://github.com/phelber/EuroSAT) dataset (Helber et al.).
- [PyTorch](https://pytorch.org/), [ExecuTorch](https://pytorch.org/executorch/), [XNNPACK](https://github.com/google/XNNPACK), [MLflow](https://mlflow.org/), [torchmetrics](https://lightning.ai/docs/torchmetrics/).
- Mobile blocks follow the MobileNetV2 inverted residual design (Sandler et al., 2018).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
