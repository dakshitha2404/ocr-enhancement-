# OCR Enhancement using Vision Language Models

An OCR pipeline that combines classical image enhancement (OpenCV) with a transformer-based Vision Language Model (**TrOCR**) to improve text extraction accuracy on low-quality and complex document images.

## What this does

- Takes clean document text-line images and synthetically degrades them (blur, noise, low contrast, skew) to simulate realistic poor-quality scans/photos.
- Runs **TrOCR** (`microsoft/trocr-base-printed`) directly on the degraded image as a baseline.
- Applies an OpenCV enhancement pipeline — denoising (Non-local Means), contrast restoration (CLAHE), deskewing, and adaptive thresholding — before running TrOCR again.
- Quantifies the improvement using **Character Error Rate (CER)** and **Word Error Rate (WER)** against ground-truth transcriptions, rather than relying on visual inspection alone.
- Includes a visual before/after/enhanced comparison.

## Why this approach

Real-world document images are rarely clean — phone photos, low-DPI scans, and faded prints are common in production identity-verification and document-intelligence pipelines. Running OCR directly on such images degrades accuracy. Rather than relying on the OCR model alone to be robust to noise, this project explicitly measures how much a lightweight, interpretable preprocessing pipeline improves extraction accuracy before the VLM ever sees the image.

## Tech stack

Python, PyTorch, Hugging Face Transformers (TrOCR), OpenCV, `evaluate`/`jiwer` (CER/WER), Google Colab

## How to run

1. Open `OCR_Enhancement_VLM.ipynb` in Google Colab (GPU recommended but not required).
2. Run all cells top to bottom. The notebook downloads a text-line dataset with ground-truth transcriptions, degrades and enhances images, runs TrOCR on both, and prints CER/WER for baseline vs. enhanced.
3. `N_SAMPLES` is kept small (40) for fast iteration — increase it for a more statistically robust result.

## Results

Baseline vs. enhanced CER/WER (and relative improvement percentage) are printed in Section 7 of the notebook after running. Exact numbers depend on the sample size and random degradation parameters at run time.

## Limitations & next steps

- Degradation is simulated rather than sourced from real poor-quality scans; a natural next step is testing against genuinely noisy real-world document photos.
- The enhancement pipeline is classical/rule-based by design for speed and interpretability; a learned restoration model could be compared against it.
- Currently evaluated on single text lines rather than full documents; extending to full-page, layout-aware extraction (e.g., LayoutLM-style models) is a planned next step.
