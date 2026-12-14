# Release checks

Release 0.2.0 contains the SiT-XL/2 sampler, its ImageNet-256 sampling and
evaluation entry points, and the corresponding results and tests.

Local verification passed: 13 SiT tests in 4.806 seconds, editable installation,
both examples' help/import checks, and the source-file scan. The local runtime
was Python 3.12.10 with PyTorch 2.7.0 on CPU.

The original SiT numerical backend is preserved. Tests compare the public
sampler against reconstructed historical imports, including bitwise latent,
accepted-state and model-query equality. They also cover the stage equations,
velocity-history moments, data alignment, optional OU calibration, zero-strength
bypass, terminal behavior and rollback.

The historical 50k evaluations are recorded in `evaluation/sit_metrics.json`.
CPU tests check the implementation; they do not rerun those GPU evaluations.
The paper Heun baseline is separately recorded in
`evaluation/heun_paper_reference.json`. The chart reads these files directly.

Run the checks from the repository root:

```bash
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python examples/sit_imagenet256.py --help
python examples/evaluate_sit.py --help
python scripts/check_release.py
```

The CI workflow runs the tests on Python 3.10, 3.11 and 3.12 with PyTorch
2.7.0 on CPU. `validation.json` records the local verification. The exact
observation-class source is hashed independently of Python's AST schema.

`RELEASE_MANIFEST.json` lists source-file sizes and SHA256 hashes. After an
intentional update, refresh it with `python scripts/update_manifest.py`.
Git attributes preserve the frozen backend's original line endings.
The repository's original MIT LICENSE is unchanged.
