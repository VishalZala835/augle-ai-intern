# Automated Curation, Vision Training & LLM Data Auditing

An end-to-end pipeline for industrial robotic arm detection, implementing the six assignment deliverables: browser image collection, Grounding DINO zero-shot annotations in COCO, geometry-aware OpenCV preprocessing, a from-scratch PyTorch detector and manual training loop, TensorBoard tracking, and a persistent retrieval-grounded data auditor with Python tools.

## Status and evidence

Status as of 2026-12-05: Python 3.12.7, PyTorch 2.5.1+cpu and torchvision 0.20.1+cpu are installed. `pip check` passes, and the seven unit tests pass. Bing collection is active; the last observed count was 126 images, so no 150-image or annotation result is claimed yet. Grounding DINO annotation, training, and the RAG demo remain pending.

Run the commands below to produce outputs on your machine. This repository does not include fabricated dataset counts, model metrics, or screenshots. `run_all.ps1` stops when an upstream stage fails. Grounding DINO and the embedding model download their open-source weights at first use. Live LLM function calling additionally requires `OPENAI_API_KEY`; the deterministic Python analysis mode works without a key.

## Architecture

1. `collect_and_annotate.py` opens Bing Images through Playwright, fetches candidate originals, verifies decodable high-resolution files, removes exact byte duplicates, and runs `IDEA-Research/grounding-dino-tiny`. It writes COCO `images`, `annotations` (`xywh` pixel boxes and area), and `categories`, then checks references, identifiers, and geometry.
2. `dataset.py` reads that COCO file, rescales boxes with OpenCV resize, applies a shared affine transform to pixels and all four box corners, clips invalid geometry, and normalizes RGB channels. The collator supports variable numbers of targets.
3. `train.py` uses five residual convolution stages (3x3 kernels capture local edges and joints; stride-2 stages reduce compute; identity/projection skips aid gradient flow) and an `S x S` one-class center/size head. BCE objectness plus weighted Smooth-L1 box regression train a hand-written loop with AdamW, ReduceLROnPlateau, gradient clipping, early stopping, TensorBoard and a best checkpoint.
4. `llm_auditor.py` chunks annotation records and metrics, embeds them with MiniLM, and persists vectors and documents in SQLite. It ranks dense vectors by cosine similarity. Queries retrieve context and call Python analyzers for tiny boxes, class counts, mean box area, and training summary. With an OpenAI key, the same tools are exposed using the Chat Completions function-call interface; without a key, a local dispatcher executes the exact Python analytics and clearly identifies the call.

## Windows PowerShell setup

From this directory, install dependencies in small, retryable groups. The installer defaults to the official PyPI CPU-compatible PyTorch wheels to avoid the 2.51 GB Windows CUDA wheel; pass `-UseCuda` to use the official CUDA 12.4 wheels when desired. A rerun skips packages whose exact pins are already satisfied.

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\install_deps.ps1
# Optional GPU build (about 2.51 GB for the PyTorch wheel):
.\install_deps.ps1 -UseCuda
```

This project targets Python 3.12 with PyTorch 2.5.1 and torchvision 0.20.1. The current host has an RTX 2050 and NVIDIA driver 610.91. CPU mode runs on the CPU despite that device; CUDA mode is optional, and the trainer automatically uses CUDA whenever the installed PyTorch build reports it available. If a download fails, rerun the script after network access recovers; it retries and preserves already installed packages.

For OpenAI-backed responses, set `$env:OPENAI_API_KEY = "..."` in the current PowerShell session. Never commit the key.

## Run the pipeline

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\python.exe collect_and_annotate.py --count 150
.\.venv\Scripts\python.exe train.py --annotations data/annotations.json --epochs 30 --batch-size 4 --size 384
.\.venv\Scripts\python.exe llm_auditor.py --coco data/annotations.json --metrics metrics.json
```

Run the full ordered workflow with `.\run_all.ps1`.
un_all.ps1`).

`collect_and_annotate.py` fails clearly when fewer than the requested number of valid images are collected. Search engine availability, provider policies, and model hosting affect this step. Training selects CUDA when PyTorch reports it, otherwise CPU. For the 4 GB RTX 2050, the default small input/batch settings are conservative; reduce `--batch-size` or `--size` if memory is tight.

## Outputs

- `data/raw/*.jpg`: collected photographs.
- `data/annotations.json`: validated COCO annotations.
- `models/best.pt`: lowest validation-loss checkpoint.
- `metrics.json`: per-epoch training and validation loss and learning rate.
- `runs/augle`: TensorBoard events, including a normalized augmented image per epoch.
- `vector_store.sqlite3`: persistent embedding index and retrieved document chunks.
- `.playwright-browsers/`: local browser installation used by Playwright.

Launch TensorBoard with `.\.venv\Scripts\tensorboard.exe --logdir runs`.

## Auditor demo

The CLI executes four real questions, each returning retrieved context, the named Python tool, and its output: small-box audit, class imbalance, mean bounding-box area, and training summary. `audit_small_boxes` defines “suspiciously small” as less than 1% of the image area; adjust the function argument for another threshold.

## Tests

Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. Tests cover OpenCV dataset scaling, affine geometry, COCO validation, detector forward/backprop, persistent vector retrieval, and the Python audit functions. The full model training run depends on real annotations from Phase 1.

## Reproducibility and limitations

Training seeds Python and Torch and uses a deterministic train/validation split. Grounding DINO detections are noisy pseudo-labels and should be reviewed before production use. This compact grid detector is a teaching baseline, not a high-accuracy deployment model. The one-category assignment domain makes class imbalance trivial until additional categories are explicitly added. Bing Images may throttle or reject automated collection. Fine-tune the confidence threshold and audit annotations for the target domain.


