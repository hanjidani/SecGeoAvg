# SecGeoAvg: Geometric-Mean Fusion of Distributed Experts

Experiments on **geometric-mean (multiplicative) aggregation** of expert outputs as an alternative to the
usual arithmetic (weighted-sum) aggregation used in mixture-of-experts and federated learning.

The motivation is privacy: a product of per-node quantities can be computed with a **secure multiplication
protocol** (secret sharing over a finite field, tolerant to dropouts and colluding semi-honest parties), so a
server can fuse the experts' outputs without seeing any individual node's output. This repository contains
the machine-learning side of the project: it checks that multiplicative fusion matches arithmetic fusion in
accuracy and studies how robust it is. The cryptographic protocol is described in the accompanying
manuscript and is not implemented here.

Part of a project at Sharif University of Technology (2025), advised by Dr. M. M. Mojahedian.

## Setting

- **Dataset:** [PAMAP2 Physical Activity Monitoring](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)
  (12 activities). Subjects 107 and 108 are held out for testing.
- **Experts (nodes):** four sensor nodes, each with its own LSTM classifier trained only on its own signals:
  **hand IMU**, **chest IMU**, **ankle IMU** and **heart rate**.
- **Baseline:** one centralized LSTM trained on all sensors together.

## Fusion adaptors

Each expert *i* sends its logits $z_i$. The adaptor normalizes them and applies a learned per-dimension gate:

$$\tilde z_i = \sigma(\alpha_i) \odot \mathrm{LayerNorm}_i(z_i)$$

| Adaptor | Fusion | File |
|---|---|---|
| Geometric (multiplicative) | $h = \tilde z_1 \odot \tilde z_2 \odot \tilde z_3 \odot \tilde z_4$ | `MoEAdaptor.py` |
| Arithmetic (weighted average) | $h = \sum_i w_i \,\mathrm{LayerNorm}_i(z_i)$, $w = \mathrm{softmax}(g)$ | `MoEArithmetic.py` |

In both cases a small MLP head maps $h$ to the 12 classes. Only the gates, norms and head are trained; the
experts are frozen.

In the geometric adaptor, gating and normalization are local to each node, so the server only has to compute
an element-wise product. That is the operation the secure multiplication protocol provides.

## Repository layout

| Path | Contents |
|---|---|
| `dataset.sh` | Downloads and extracts PAMAP2 into `PAMAP2_Dataset_Final/` |
| `functions.py` | Data loading, cleaning, train/test split, noise injection, sliding windows |
| `models.py` | LSTM experts (Keras and PyTorch versions) and their training loops |
| `handtraining.py`, `chesttraining.py`, `ankletraining.py`, `hrtraining.py` | Train each node's expert |
| `basetraining.py` | Train the centralized baseline |
| `MoEAdaptor.py` | Train the geometric (multiplicative) fusion adaptor |
| `MoEArithmetic.py` | Train the arithmetic (weighted-average) fusion adaptor |
| `MoEInference.py` | Distributed inference: each node gates its own logits, the server only multiplies |
| `MoENoise.py` | Robustness of geometric vs. arithmetic vs. baseline to Gaussian sensor noise |
| `MoERobusttest.py` | Accuracy when one expert drops out (neutral-input and mean-logit fallbacks) |
| `alphas.py` | Prints the learned gate vectors $\alpha_i$ and $\sigma(\alpha_i)$ |
| `models/` | Trained checkpoints for the experts, the baseline and both adaptors |
| `Noise/` | Noise-robustness results (CSV) and plots |
| `*.sh` | SLURM job scripts, one per Python entry point |

## Running

```bash
bash dataset.sh                      # 1. get PAMAP2
python handtraining.py               # 2. train the four experts
python chesttraining.py
python ankletraining.py
python hrtraining.py
python basetraining.py               # 3. centralized baseline
python MoEAdaptor.py                 # 4. geometric adaptor (also caches train/test logits)
python MoEArithmetic.py              # 5. arithmetic adaptor
python MoEInference.py               # 6. distributed inference
python MoENoise.py                   # 7. noise robustness -> CSV + plot
python MoERobusttest.py              # 8. missing-expert robustness
```

On a SLURM cluster, submit the matching script instead, for example `sbatch MoErun.sh`. The scripts activate a
conda environment named `medfuse`.

**Requirements:** Python 3, PyTorch, TensorFlow/Keras, scikit-learn, pandas, NumPy, matplotlib, seaborn, tqdm.

## Status

Research code from an unpublished project, shared for reference. Scripts are standalone experiment files,
not a packaged library, and paths assume you run them from the repository root.
