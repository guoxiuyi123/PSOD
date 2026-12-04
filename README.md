# GRFD (Point-Supervised Object Detection)

> [!IMPORTANT]
> **Code Release Notice:** This repository currently provides the **core algorithm implementations** (GRM and FDPN/GFFM) along with standalone unit tests for verification. **The full codebase**—including end-to-end training pipelines, dataset conversion/evaluation scripts, configuration files, ONNX/TensorRT edge deployment benchmarks, and pretrained weights—**will be publicly released upon acceptance of the paper.**

## Overview

This repository hosts the key technical modules of **GRFD**, a decoupled point-supervised object detection framework:

- **Geometry Rectification Module (GRM)** (`core/grm/`):
  - Enforces strict point-only supervision by rejecting ground-truth bounding-box geometry fields (`bbox`, `area`, `segmentation`, `true_bbox`).
  - Performs local spatial prompt perturbation around each click annotation and ranks candidate masks using a ground-truth-free multi-criteria reliability score (SAM confidence, isoperimetric mask compactness, and unsupervised scale-location plausibility).
  - Applies quality-gated iterative box refinement and bounded reliability-guided scale calibration.
- **Focusing Diffusion Pyramid Network (FDPN & GFFM)** (`core/fdpn.py`):
  - Replaces sequential FPN+PAN aggregation with a focus-centered **Guided Focusing Fusion Module (GFFM)** built upon deployment-friendly depthwise separable convolutions (`DSConv`).
  - Integrates three complementary branches—dynamic multi-kernel spatial enhancement, 2D Haar wavelet frequency enhancement, and cross-scale discrepancy/consistency guidance—followed by two-stage bidirectional `C2f` diffusion.

## Repository Structure

```text
PSOD/
├── README.md                              # Repository overview and full-release notice
├── core/
│   ├── __init__.py                        # Public exports for GRM and FDPN/GFFM
│   ├── fdpn.py                            # Standalone FDPN & GFFM (DSConv, 3-branch fusion, 2-stage diffusion)
│   └── grm/
│       ├── __init__.py
│       ├── points_to_pseudoboxes.py       # Strict point-only pipeline, quality-gated refinement & scale calibration
│       └── sam_point_adapter.py           # SAM point prompt adapter, compactness & unsupervised reliability scoring
└── tests/
    └── test_core.py                       # Standalone unit tests for GRM logic and FDPN/GFFM forward passes
```

## Quick Verification

### Minimal Requirements

- Python `>= 3.8`
- `torch`, `numpy`, `Pillow`, `tqdm` (optional: `scipy` for binary hole filling; falls back cleanly if absent)

### Run Standalone Tests

Verify strict point-only leakage guards, mask compactness computation, unsupervised reliability scoring, quality-gated GRM refinement, GFFM three-branch ablations, and multi-scale `640x640` FDPN forward passes:

```bash
python -m unittest discover -s tests -v
```

You can also run a quick standalone forward check of `FDPN`:

```bash
python core/fdpn.py
```

## Release Roadmap

- [x] Core module implementation of **GRM** (`core/grm/`)
- [x] Core module implementation of **FDPN / GFFM** (`core/fdpn.py`)
- [x] Standalone unit tests (`tests/test_core.py`)
- [ ] Full training and inference framework *(to be released upon paper acceptance)*
- [ ] Dataset point-conversion and COCO/CorLoc evaluation scripts *(to be released upon paper acceptance)*
- [ ] Experiment YAML configurations and pretrained checkpoints *(to be released upon paper acceptance)*
- [ ] ONNX export and edge TensorRT benchmarking suite *(to be released upon paper acceptance)*
