# HailMary ML Modules

This directory contains the machine-learning and clinical-signal prototypes behind HailMary.

The backend imports the maintained modules in `mltb_modules/`:

- `tb_detection.py` — TorchXRayVision-based chest X-ray inference, opacity heuristics, and Grad-CAM generation
- `pdf_analysis.py` — medical-report text extraction and structured TB-related signal parsing
- `tps.py` — normalized Treatment Progress Score calculation

The scripts at this directory's root are standalone research prototypes and sample-driven experiments. They are not part of the FastAPI runtime path.

## Safety

These modules provide experimental decision-support signals. They are not validated medical devices and must not be used as a substitute for microbiological testing, radiologist review, pulse oximetry, or clinical judgment.
