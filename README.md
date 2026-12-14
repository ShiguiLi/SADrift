# SADrift: Inference-Time Self-Aligned Drift for Few-Step Flow Matching

<p align="center">
  <a href="https://neurips.cc/virtual/2026/loc/sydney/poster/155309"><img src="docs/images/NeurIPS-logo.svg" width="240" alt="NeurIPS"></a>
</p>

<p align="center">
  <a href="https://neurips.cc/virtual/2026/loc/sydney/poster/155309"><img src="https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg" alt="NeurIPS 2026"></a>
  <a href="https://openreview.net/forum?id=6ZIc3ymky8"><img src="https://img.shields.io/badge/OpenReview-6ZIc3ymky8-8c1b13.svg" alt="OpenReview"></a>
  <a href="https://arxiv.org/abs/2612.11580"><img src="https://img.shields.io/badge/arXiv-2612.11580-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.11580"><img src="https://img.shields.io/badge/HuggingFace-Paper-ffd21e.svg" alt="Hugging Face Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

Official repository for the **NeurIPS 2026** paper **Inference-Time Self-Aligned Drift for Few-Step Flow Matching** ([Poster Page](https://neurips.cc/virtual/2026/loc/sydney/poster/155309) · [OpenReview](https://openreview.net/forum?id=6ZIc3ymky8)).

SADrift is a **training-free** inference-time sampler for few-step Flow Matching
models. It uses the model's own velocity history and data-coordinate alignment
to mitigate conditional-mean concentration, without retraining or an external
guidance model. The SiT implementation adds no model calls to its Heun sampling loop.

This release provides **SiT-XL/2 image generation on ImageNet 256×256**, with
deterministic SADrift by default and an optional calibrated OU mode (`use_ou=True`).

## Installation

SADrift is a lightweight, **inference-only** library whose core depends only on
PyTorch (Python 3.10+, PyTorch 2.2+). Install it in your existing SiT environment,
or set up a new inference environment below.

### Existing model environment — recommended

Activate the environment that already runs your model, then install the library
without changing its dependencies:

```bash
git clone https://github.com/ShiguiLi/SADrift.git
cd SADrift
python -m pip install --no-deps -e .
```

The SiT model definition is included in this repository; the bundled example
does not require a separate clone of the official SiT repository. If your
environment is missing the VAE or backbone utilities, install the `sit` extra:

```bash
python -m pip install -e '.[sit]'
```

This extra supplies Diffusers for VAE loading, timm, NumPy, Pillow and tqdm.

### Fresh environment

First install a PyTorch build appropriate for your platform and CUDA setup using
the [official PyTorch instructions](https://pytorch.org/get-started/locally/).
Then clone this repository and install the extras you need:

```bash
python -m pip install -e '.[sit]'       # SiT backbone and VAE example
python -m pip install -e '.[dev]'       # Tests and release checks
```

These extras cover inference and CPU tests. The separate ADM evaluation setup
for 50k ImageNet metrics is described in
[Reproducibility](docs/REPRODUCIBILITY.md).

### Pretrained assets

Place local assets under `./assets/`, or pass their locations to the example's
command-line arguments. Third-party weights and evaluation data are downloaded
separately:

- **SiT-XL/2 checkpoint** — `./assets/SiT-XL-2-256x256.pt`: obtain the pretrained weights from the [official SiT repository](https://github.com/willisma/SiT).
- **SD VAE** — `./assets/sd-vae-ft-ema/`: download the complete [stabilityai/sd-vae-ft-ema](https://huggingface.co/stabilityai/sd-vae-ft-ema) model directory, including its configuration and weights.
- **ADM evaluation assets** — `VIRTUAL_imagenet256_labeled.npz` and `classify_image_graph_def.pb`, required for the 50k metrics only: follow the [guided-diffusion evaluation instructions](https://github.com/openai/guided-diffusion/tree/main/evaluations) and [Reproducibility](docs/REPRODUCIBILITY.md).

## Quick Start: SiT-XL/2

### Python API

```python
from sadrift import SADrift

# model: eval-mode SiT-XL/2; z: [B, 4, 32, 32]; labels: torch.long [B]
sampler = SADrift(nodes=20, cfg_scale=1.5, seed=2)
result = sampler.sample(model, z, labels)
latents = result.latents

# Optional calibrated local OU extension
sampler_ou = SADrift(nodes=20, cfg_scale=1.5, seed=2, use_ou=True)
result_ou = sampler_ou.sample(model, z, labels)
```

Deterministic SADrift is the default. Set `strength=0` for the raw Heun baseline.
The OU extension uses its own random generator for reproducible sampling,
controlled by `seed` and `batch_index`.

### Generate images

Supply local model weights and a local VAE directory:

```bash
python examples/sit_imagenet256.py \
  --checkpoint ./assets/SiT-XL-2-256x256.pt \
  --vae ./assets/sd-vae-ft-ema \
  --nodes 20 \
  --num-samples 8 --batch-size 8 \
  --output ./example_outputs/sit
```

Add `--use-ou` for the stochastic extension or `--strength 0` for the baseline.
Full 50k sampling and evaluation commands are in
[Reproducibility](docs/REPRODUCIBILITY.md).

## Benchmark Results

**SiT-XL/2 · ImageNet 256×256 · 50,000 samples · CFG=1.5.**
Our released-code runs use a single GPU, seed=2 and batch=3125.

![Paper Heun baseline and released SADrift FID versus Steps](docs/images/SADrift-FID-vs-Steps.svg)

| Method | Steps | FID ↓ | sFID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heun (paper reference) | 5 | 14.64 | 22.11 | 148.39 | 0.6590 | 0.5155 |
| **SADrift (default)** | 5 | 8.3013 | 14.1780 | 185.05 | 0.7130 | 0.5490 |
| SADrift (`use_ou=True`) | 5 | 8.3061 | 14.2324 | 184.56 | 0.7146 | 0.5415 |
| Heun (paper reference) | 20 | 2.20 | 4.73 | 250.65 | 0.8009 | 0.6000 |
| **SADrift (default)** | 20 | 1.8904 | 4.5381 | 265.97 | 0.8091 | 0.6071 |
| SADrift (`use_ou=True`) | 20 | 1.8875 | 4.5403 | 265.41 | 0.8088 | 0.6049 |

For the released SiT sampler, `Steps` counts the time-grid nodes, including both
endpoints (`nodes` in the API and CLI). Heun rows reproduce the paper's Table 1
values and reported 5/20 settings as a reference; exact protocol matching with
these code runs has not yet been verified. See
[Reproducibility](docs/REPRODUCIBILITY.md) for the sampling and evaluation setup,
and [evaluation/sit_metrics.json](evaluation/sit_metrics.json) for full-precision results.
The figure and table use the same values. Lines connect the available 5/20
results; no intermediate SADrift scores are estimated. The Heun reference
values are recorded in [evaluation/heun_paper_reference.json](evaluation/heun_paper_reference.json).

## How It Works

- **Velocity history:** a damped EMA and nonuniform time-lag moments guide the Heun predictor and stage correction.
- **Data-coordinate alignment:** raw clean predictions provide a history window for structure and detail alignment.
- **Optional local OU:** a calibrated stochastic extension uses the same model predictions and a private random stream.

See [Methods](docs/METHODS.md) for the equations and implementation details.

Deterministic SADrift is recommended by default. The optional OU mode has
similar FID in these runs; see [Methods](docs/METHODS.md#optional-calibrated-local-ou)
for calibration details.

## Tests & Documentation

```bash
python -m unittest discover -s tests -v
python scripts/check_release.py
```

- [Methods](docs/METHODS.md) — Heun stages, data alignment and optional OU.
- [Reproducibility](docs/REPRODUCIBILITY.md) — ImageNet-256 sampling and evaluation.
- [SiT API](docs/INTERFACES.md) — Sampler inputs and configuration.

## Citation

If you find this work useful, please cite our NeurIPS 2026 paper:

```bibtex
@inproceedings{li2026inferencetime,
  title={Inference-Time Self-Aligned Drift for Few-Step Flow Matching},
  author={Shigui Li and JIAN XU and Wei Chen and Junmei Yang and Fei Wang and Daiguo Zhou and Delu Zeng},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=6ZIc3ymky8}
}
```

Preprint version:

```bibtex
@misc{li2026sadrift,
  title={Inference-Time Self-Aligned Drift for Few-Step Flow Matching},
  author={Shigui Li and Jian Xu and Wei Chen and Junmei Yang and Fei Wang and Daiguo Zhou and Delu Zeng},
  year={2026},
  eprint={2612.11580},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.11580}
}
```

## License

[MIT License](LICENSE). The SiT backbone retains its original MIT notice; see
[third-party notices](THIRD_PARTY_NOTICES.md).
