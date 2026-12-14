# Public repository layout

```text
SADrift/
├── .github/
│   └── workflows/
│       └── tests.yml
├── docs/
│   ├── images/
│   │   ├── NeurIPS-logo.svg
│   │   └── SADrift-FID-vs-Steps.svg
│   ├── DIRECTORY_TREE.md
│   ├── INTERFACES.md
│   ├── METHODS.md
│   ├── RELEASE_CHECKS.md
│   └── REPRODUCIBILITY.md
├── evaluation/
│   ├── heun_paper_reference.json
│   └── sit_metrics.json
├── examples/
│   ├── evaluate_sit.py
│   └── sit_imagenet256.py
├── provenance/
│   └── frozen_sources.json
├── scripts/
│   ├── check_release.py
│   ├── plot_sit_metrics.py
│   └── update_manifest.py
├── src/
│   └── sadrift/
│       ├── _sit_backend/
│       │   ├── algorithm/
│       │   │   ├── __init__.py
│       │   │   ├── gp_adapter.py
│       │   │   ├── gp_registry.py
│       │   │   ├── observation.py
│       │   │   ├── ps_core.py
│       │   │   ├── ps_registry.py
│       │   │   ├── ps_sampling.py
│       │   │   ├── recipes.py
│       │   │   ├── stage_drift.py
│       │   │   └── window_branch.py
│       │   ├── difa/
│       │   │   ├── __init__.py
│       │   │   ├── core.py
│       │   │   ├── guidance4.py
│       │   │   ├── history.py
│       │   │   ├── unified.py
│       │   │   └── universal4.py
│       │   ├── difa_adapter/
│       │   │   ├── __init__.py
│       │   │   ├── guidance4.py
│       │   │   └── sit.py
│       │   ├── SiT_LICENSE.txt
│       │   ├── __init__.py
│       │   ├── model.py
│       │   └── packing.py
│       ├── __init__.py
│       ├── heun_stage.py
│       └── sit.py
├── tests/
│   ├── _reference_worker.py
│   ├── parity_fixture.py
│   ├── sit_oracle.py
│   ├── test_sit_equations.py
│   └── test_sit_parity.py
├── .gitattributes
├── .gitignore
├── CITATION.cff
├── LICENSE
├── MANIFEST.in
├── README.md
├── RELEASE_MANIFEST.json
├── THIRD_PARTY_NOTICES.md
├── pyproject.toml
└── validation.json
```

Install from the repository root. Runtime caches, build metadata, test artifacts,
model weights and historical experiment archives are excluded.

`src/sadrift/` is the only installable namespace. The verified SiT backend stays
private under `_sit_backend/`; `sit.py` and `heun_stage.py` expose the deterministic
default and the `use_ou` switch. `validation.json` records local checks;
`RELEASE_MANIFEST.json` lists the exact source-file sizes and SHA256 hashes.

The benchmark figure uses `evaluation/sit_metrics.json` and the separately
labeled `evaluation/heun_paper_reference.json`. To redraw it, install Matplotlib
separately and run `python scripts/plot_sit_metrics.py`.
Matplotlib is not a sampling dependency.
