# SecGeoAvg: Secure Geometric-Mean Aggregation for Mixture-of-Experts and Federated Learning

Research code on **geometric-mean (multiplicative) aggregation** as an alternative to the usual arithmetic
(weighted-sum) aggregation, in two settings:

- **Mixture-of-experts fusion**: several experts, each seeing only its own data, are fused by an element-wise
  product of gated, normalized outputs instead of a weighted sum.
- **Federated learning**: client model updates are combined with a sign-preserving geometric mean instead of
  FedAvg's arithmetic mean.

The motivation is privacy. A geometric mean is an arithmetic mean in the log domain, so it can be computed with
**secret-shared secure aggregation**: the server learns the aggregate but no individual client's contribution.
The `federated/` experiments include a working implementation of such a protocol.

Project at Sharif University of Technology (2025), advised by Dr. M. M. Mojahedian.

## Repository layout

| Folder | What it studies | Data |
|---|---|---|
| [`pamap2_moe/`](pamap2_moe) | Multiplicative vs. additive fusion of four sensor experts; distributed inference; robustness to noise and missing experts | PAMAP2 |
| [`federated/`](federated) | Geometric-mean aggregation in federated learning, in plaintext and under secure aggregation | MNIST |
| [`cifar100_fusion/`](cifar100_fusion) | Multiplicative fusion of image-classification experts, on logits or features, with IID and non-IID experts | CIFAR-100 |

Each folder is self-contained: run its scripts from inside that folder. Every Python entry point has a matching
SLURM script (`*.sh`); the PAMAP2 scripts activate a conda environment named `medfuse`.

**Requirements:** Python 3, PyTorch, torchvision, TensorFlow/Keras (PAMAP2 experts), scikit-learn, pandas,
NumPy, matplotlib, seaborn, tqdm, and Weights & Biases (CIFAR-100 logging).

---

## 1. `pamap2_moe/`: sensor experts on PAMAP2

**Setting.** [PAMAP2 Physical Activity Monitoring](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring),
12 activities. Four nodes, each with its own LSTM trained only on its own signals: **hand IMU**, **chest IMU**,
**ankle IMU** and **heart rate**. A centralized LSTM on all sensors is the baseline.

**Fusion adaptors.** Each expert *i* produces logits $z_i$, which are normalized and passed through a learned
per-dimension gate, $\tilde z_i = \sigma(\alpha_i) \odot \mathrm{LayerNorm}_i(z_i)$. Then:

| Adaptor | Fusion | Script |
|---|---|---|
| Geometric (multiplicative) | $h = \tilde z_1 \odot \tilde z_2 \odot \tilde z_3 \odot \tilde z_4$ | `MoEAdaptor.py` |
| Arithmetic (weighted average) | $h = \sum_i w_i\,\mathrm{LayerNorm}_i(z_i)$, $w = \mathrm{softmax}(g)$ | `MoEArithmetic.py` |

A small MLP head maps $h$ to the classes; the experts stay frozen. In the geometric adaptor, gating and
normalization happen locally on each node, so the server only multiplies.

```bash
cd pamap2_moe
bash dataset.sh                                   # download PAMAP2
python handtraining.py; python chesttraining.py   # train the four experts
python ankletraining.py; python hrtraining.py
python basetraining.py                            # centralized baseline
python MoEAdaptor.py                              # geometric adaptor (caches expert logits)
python MoEArithmetic.py                           # arithmetic adaptor
python MoEInference.py                            # distributed inference: nodes gate, server multiplies
python MoENoise.py                                # robustness to Gaussian sensor noise -> CSV + plot
python MoERobusttest.py                           # accuracy when one expert is missing
python alphas.py                                  # inspect the learned gates
```

`models/` holds trained checkpoints for the experts, the baseline and both adaptors; `Noise/` holds the
noise-robustness results and plots. Shared helpers are in `functions.py` (data) and `models.py` (LSTMs).

## 2. `federated/`: secure geometric-mean aggregation on MNIST

**Setting.** MNIST split across 100 clients (600 samples each), IID or Dirichlet non-IID ($\alpha = 0.5$), with
10% of clients sampled per round and a two-layer MLP. Nine local-training configurations vary the local epochs $E$, batch size $B$ and number of
local updates $u$.

**Methods compared**

| Name | Client training | Server aggregation |
|---|---|---|
| FedAvg | SGD | weighted arithmetic mean |
| FedProx | SGD + proximal term ($\mu = 0.1$) | weighted arithmetic mean |
| ARU | proximal term with an adaptive $\mu$, raised or lowered from local vs. global loss | weighted arithmetic mean |
| REA | SGD | sign-preserving geometric mean |
| ARU-REA | adaptive $\mu$ | sign-preserving geometric mean |
| ARU-REA-ENC | adaptive $\mu$ | the same geometric mean, computed under **secure aggregation** |

**Geometric-mean aggregation** (`rea`). Model weights can be negative, so the mean is taken in an asinh
domain: the magnitude is $\left|\sinh\!\big(\sum_i w_i \operatorname{asinh}(u_i)\big)\right|$ and the sign is
that of the arithmetic mean $\sum_i w_i u_i$.

**Secure aggregation** (`secure_sum`, `secure_rea`). Both weighted sums above are computed with a Shamir-style
masking protocol over $\mathbb{Z}_p$ ($p = 2^{31}-1$): updates are quantized to fixed point, each client masks
its value with a random $z_i$ and secret-shares $z_i$ with a degree-$T$ polynomial, and the server recovers only
$\sum_i z_i$ by Lagrange interpolation, so only the total is revealed. It tolerates up to $T = 2$ semi-honest
colluding parties. This implementation assumes no client dropouts.

In every logged configuration, ARU-REA-ENC reaches **exactly the same accuracy** as plaintext ARU-REA, so the
protocol computes the aggregate without loss. The logs also record the extra aggregation time it costs.

```bash
cd federated
python s1.py   # configs 1–3 -> s1.csv
python s2.py   # configs 4–6 -> s2.csv
python s3.py   # configs 7–9 -> s3.csv
python run_all_configs.py   # all nine configs in one run -> table3_all.csv
```

`curves_*.png` are accuracy curves per split and configuration. Note: the logged CSVs come from short runs
(`R = 1` communication round), which are enough to check the secure protocol against plaintext but not to compare
final accuracies; set `R` in the script for full training.

## 3. `cifar100_fusion/`: multiplicative fusion of image experts on CIFAR-100

**Setting.** Four WideResNet-28-10 experts on CIFAR-100, fused by a gated multiplicative adaptor as in
`pamap2_moe/`.

| Script | Purpose |
|---|---|
| `train_iid_cifarnet.py` | IID experts: each sees a shared 40% of the training set plus its own disjoint 15% |
| `train_noniid_cifarnet.py` | Non-IID experts: expert *i* sees only classes $25i$ to $25i+24$ |
| `train_wrn_cifar100.py` | Single WideResNet on all of CIFAR-100 (baseline) |
| `train_mul_fusion_iid_logit.py`, `train_mul_fusion_iid_feature.py` | Fuse IID experts on logits or on penultimate features |
| `train_mul_fusion_noniid_logit.py`, `train_mul_fusion_noniid_feature.py` | Fuse non-IID experts (logits padded to 100 classes) |

Train the experts first, then a fusion script; expert outputs are cached in `cached_fusion/`. Runs log to
Weights & Biases (project `PuGA`). No results or checkpoints are stored in this folder.

---

## Status and credits

Research code from an unpublished project, shared for reference. Scripts are standalone experiment files, not a
packaged library.

The `federated/` code was first committed by Amirhossein Abedi; the git history of each part is preserved.
