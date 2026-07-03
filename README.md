# ABZT Validation — Simulation & Benchmark Code

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USERNAME/abzt-validation/blob/main/abzt_validation_simulation.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

> Replace `USERNAME` and the Zenodo DOI after creating the repository and the
> first release — see [`docs/ZENODO_SETUP.md`](docs/ZENODO_SETUP.md).

This repository contains the simulation and benchmark code that reproduces
every figure and table in the experimental validation section of:

> N. Almubarak, S. Alamri, S. Alasmarai, A. Alsumayt *et al.*,
> "Adaptive Behavioral Zero Trust Framework with Dynamic Encryption
> Coordination for Real-Time Smart CCTV Streaming," *Sensors*, 2026.
> DOI: 10.3390/xxxxx *(update after acceptance)*

## What it does

A single script, [`abzt_validation_simulation.py`](abzt_validation_simulation.py),
runs four experiments that validate the Adaptive Behavioral Zero Trust (ABZT)
framework:

1. **Behavioral classifier (Layer 4).** Generates a synthetic dataset of 6200
   streaming sessions (benign + four threat scenarios: MITM, session
   hijacking, insider threat, compromised IoT device) described by 12
   behavioral/contextual features, and trains a Random Forest classifier.
2. **Dynamic risk engine (Layers 5–6).** Implements the multi-factor risk
   score *R(t) = f(I, D, C, B, H, T)* with configurable thresholds
   (θ₁, θ₂, θ₃) mapped to access decisions and encryption tiers.
3. **Adaptive encryption benchmark (Layer 7).** Measures the per-frame cost of
   the risk-to-cipher mapping — AES-128-GCM, ChaCha20-Poly1305, and
   AES-256-GCM with forward-secrecy key rotation (X25519 + HKDF) — on 60 KB
   video-frame payloads using the OpenSSL-backed `cryptography` library.
4. **Closed-loop simulation (Layer 9).** Runs 400 live sessions with
   mid-stream attack onset and reports detection latency, false
   positive/negative rates, termination correctness, and the
   security–performance trade-off.

Example output (Figure 9 of the paper — closed-loop risk trajectories):

![Risk trajectories](docs/example_risk_trajectories.png)

## Quick start

**Google Colab (no installation):** click the *Open in Colab* badge above,
then *Runtime → Run all*. Packages install automatically and a ZIP of all
outputs downloads when the run completes (≈1–2 minutes).

**Local:**

```bash
git clone https://github.com/USERNAME/abzt-validation.git
cd abzt-validation
pip install -r requirements.txt
python abzt_validation_simulation.py
```

Outputs are written to `./abzt_outputs/` and bundled into
`abzt_validation_outputs.zip`.

## Outputs

| File | Paper item |
|---|---|
| `fig1_confusion_matrix.png` | Figure 7 |
| `fig2_feature_importance.png` | Figure 8 |
| `fig3_risk_trajectories.png` | Figure 9 |
| `fig5_detection_latency.png` | Figure 10 |
| `fig4_encryption_benchmark.png` | Figure 11 |
| `fig6_tier_occupancy_tradeoff.png` | Figure 12 |
| `table1_classifier_metrics.csv` | Table 8 |
| `table2_closedloop_metrics.csv` | Table 9 |
| `table3_encryption_benchmark.csv` | Table 10 |

## Expected results

The random seed is fixed (`seed = 42`), so the dataset, classifier, and
closed-loop metrics are **deterministic**:

| Metric | Value |
|---|---|
| Behavioral classifier accuracy | 96.58% |
| Attacks escalated to High risk / terminated | 100% / 100% |
| False positive rate (benign escalated to High) | 1.5% |
| Benign sessions wrongly terminated | 0% |
| Detection latency (mean / median / p95) | 4.62 s / 4.0 s / 8.0 s |

The **encryption benchmark timings vary with the host CPU** (they are wall-clock
measurements). On an x86-64 processor with AES-NI, expect on the order of
0.02–0.05 ms/frame per tier; on hardware without AES instructions,
ChaCha20-Poly1305 typically becomes the fastest suite, which is why the
framework assigns it to the medium tier.

## Configuration

Key parameters are defined near the top of their experiment blocks in the
script: risk weights `W`, thresholds `THETA1/2/3`, frame size, key-rotation
interval, session counts, and attack severity ranges. They are calibration
parameters — deployments may retune them.

## How to cite

Cite the paper (see `CITATION.cff` / the *Cite this repository* button on
GitHub) and, for the code itself, the archived Zenodo release DOI.

## License

MIT — see [`LICENSE`](LICENSE).
