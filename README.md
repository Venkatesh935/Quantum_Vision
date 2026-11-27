# QVision AI: hybrid quantum image intelligence

A Streamlit app that analyses an image with five engines and says how sure it is:

| Mode | Engine | What it does |
|---|---|---|
| **Auto** | all of the below | Runs a quick check with every engine, suggests the analyses that apply and explains why |
| **General recognition** | CLIP ViT-B/32 | Matches the image against 308 built-in labels in 9 packs, or your own labels |
| **Object detection** | Faster R-CNN MobileNetV3-Large FPN | Boxes and counts for the 80 COCO object classes, including an estimated person count |
| **OCR** | EasyOCR | Reads English, Hindi, Marathi, Kannada and Telugu text |
| **Traffic signs** | CNN trained here on GTSRB | Classifies 43 German traffic-sign types and rejects anything else |
| **Hybrid quantum** | ResNet18 + 4-qubit PennyLane circuit | A research classifier for 4 CIFAR-10 classes, compared fairly with classical baselines |

Inputs that no engine handles are reported as *uncertain*, *unsupported* or *out of scope*, never
forced into a label. Every number the app displays comes from a real model run or a saved
evaluation file. Everything runs on a CPU, offline after the first download, with no paid APIs.

![Home screen](docs/screenshots/01_home.png)

## Contents

[Quick start](#quick-start) · [Using the app](#using-the-app) · [Results](#results) ·
[Architecture](#architecture) · [Training and evaluation](#training-and-evaluation) ·
[Model and data locations](#model-and-data-locations) · [Troubleshooting](#troubleshooting) ·
[Limitations](#limitations) · [Licences](#licences) · [References](#references)

## Quick start

Windows, PowerShell, Python 3.12 (64-bit). Check which Pythons you have with `py -0p`.

```powershell
# 1. Create the virtual environment OUTSIDE OneDrive (OneDrive sync breaks large venvs)
py -3.12 -m venv C:\venvs\qvision
C:\venvs\qvision\Scripts\Activate.ps1

# 2. Install the pinned dependencies (includes CPU-only PyTorch from the official index)
cd "C:\path\to\Qvesion"
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Check the environment (versions + a tiny quantum circuit forward/backward pass)
python scripts\check_env.py

# 4. Run the tests (about 1 minute; tests whose models are missing are skipped with a reason)
python -m pytest -q

# 5. Start the app
streamlit run app.py
```

The browser opens at `http://localhost:8501`. On first use each engine downloads its weights;
the app shows the size before it does. After that everything works offline.

`requirements.txt` holds exact versions from `pip freeze` of a clean install. `requirements.in`
lists the top-level packages if you need to re-resolve them.

The two trained checkpoints (`models/gtsrb_cnn.pt`, `models/quantum_hybrid.pt`) are not in
version control. Train them with the commands under [Training and evaluation](#training-and-evaluation);
until then, those two modes explain what to run.

## Using the app

1. Pick a **mode** in the sidebar (Auto is the default), then choose an image source above the
   image:
   - **Upload:** a PNG, JPG or WebP file (up to 10 MB and 36 megapixels).
   - **Camera photo:** a snapshot from your browser's camera. The browser asks for permission once.
   - **Live camera:** the webcam of the computer running the app, with real-time object detection
     (about 2 frames per second on a laptop CPU) and an estimated person count. Click **Capture this
     frame** to freeze a frame and analyze it in any mode. The camera switches off when you click
     Stop, change the source, press Reset, or after 5 minutes.
2. Click **Analyze**. Results appear in the **Results** tab; **Details** has the raw scores and
   timings, **Model info** explains each model, and **Evaluation** shows the saved benchmark results.
3. Changing a setting hides the old result until you analyse again, so a stale result is never
   shown as current. Sliders that only filter (detection score, OCR confidence) update instantly.

Uploads and camera frames are processed in memory and never written to disk (a test checks this
for uploads). Live detection finds the class "person" only; it never identifies anyone.

## Results

Measured on this project's laptop CPU. Every figure comes from a file in `outputs/`;
`outputs/evaluation/report.md` has the full tables and `LIMITATIONS.md` explains what they do not show.

| Engine | Test | Result |
|---|---|---|
| Object detection | COCO val2017, all 5,000 photos | mAP 0.320 (torchvision publishes 0.328) |
| General recognition | CIFAR-10 test, zero-shot, 10,000 images | 89.2% top-1 (published 91.3%) |
| General recognition | 1,970 COCO photos, 80 COCO names | Top label names a pictured object in 85.4% |
| OCR | Rendered text, 6 damage conditions | Character error rate: English 0.018, Marathi 0.033, Hindi 0.048, Telugu 0.085, Kannada 0.125 |
| Traffic signs | GTSRB test, 12,630 images | 97.59% accuracy; 99.81% on the 89.4% it accepts |
| Hybrid quantum | CIFAR-10 (4 classes), 3 seeds | 80.02 ± 7.14%, against 89.22 ± 0.68% for a parameter-matched classical layer |

The hybrid quantum model **does not beat** its classical baselines, and simulating it on a CPU
gives no speed-up. The project reports this plainly: the quantum part is a measured experiment,
not a performance claim.

## Architecture

```mermaid
flowchart LR
    U[Upload] --> P[preprocessing.py<br/>validate · orient · strip metadata<br/>quality checks]
    P --> M{Mode}
    M -->|Auto| R[image_router.py<br/>quick probes + rules]
    M -->|General| C[general_recognition.py<br/>CLIP + prompt ensembling<br/>confidence bands]
    M -->|Detection| D[object_detection.py<br/>Faster R-CNN + per-class NMS]
    M -->|OCR| O[ocr_engine.py<br/>EasyOCR + deskew/upscale/threshold]
    M -->|Traffic| T[traffic_signs.py<br/>GTSRB CNN + calibrated rejection]
    M -->|Quantum| Q[quantum_inference.py<br/>ResNet18 → 4-qubit circuit]
    R --> C & D & O & T & Q
    C & D & O & T & Q --> UI[app.py + src/ui<br/>result cards · charts · warnings]
    REG[model_registry.py<br/>lazy loading · safe weights · clear errors] -.-> C & D & O & T & Q
    OUT[(outputs/*.json)] --> UI
```

| Layer | Files |
|---|---|
| App and UI | `app.py`, `src/ui/` (theme, components, Plotly charts), `.streamlit/config.toml` |
| Engines | `src/general_recognition.py`, `object_detection.py`, `ocr_engine.py`, `traffic_signs.py`, `quantum_model.py`, `classical_model.py`, `quantum_inference.py`, `image_router.py` |
| Shared | `config.py` (every threshold), `src/preprocessing.py`, `src/results.py`, `src/calibration.py`, `src/model_registry.py` |
| Training | `training/train_gtsrb.py`, `training/train_quantum.py`, `training/datasets.py`, `training/metrics.py` |
| Evaluation | `evaluate.py`, `evaluation/` (COCO loader, text renderer, tasks, report) |
| Scripts | `scripts/check_env.py`, `try_*.py` (command-line versions of each mode), `benchmark.py`, `benchmark_quantum.py` |
| Tests | `tests/` (333 tests: unit, security, offline/missing-model, camera with a fake webcam, headless app) |

**Security choices**
- Models come only from official sources: the Hugging Face Hub (CLIP, pinned to a commit),
  torchvision, EasyOCR's GitHub releases and PennyLane.
- Checkpoints load with `torch.load(weights_only=True)`, and CLIP loads from safetensors.
- EasyOCR's own loader is unsafe, so its weight files are first checked against EasyOCR's
  published MD5 and proved loadable with `weights_only=True`.
- No remote code runs, and no secrets are needed.
- `tests/test_security.py` enforces these rules on every source file.

## Training and evaluation

```powershell
# Traffic-sign CNN: downloads GTSRB (~333 MB), ~20 min on CPU. Writes models/ and outputs/gtsrb/
python training\train_gtsrb.py --download

# Hybrid quantum vs classical: CIFAR-10 (~170 MB); main models, ablations and 3 seeds.
# Long on CPU; --resume continues after an interruption. Writes models/ and outputs/quantum/
python training\train_quantum.py --download
python scripts\benchmark_quantum.py          # simulation cost vs number of qubits

# Speed of every engine (median of 10 runs)
python scripts\benchmark.py

# Final evaluation on public benchmarks (~1 hour; keep the charger in)
python -m evaluation.coco                    # COCO val2017 from the official host, ~1 GB, once
python evaluate.py                           # detection, CLIP, OCR, routing, quality + report
python evaluate.py --tasks detection --limit 200   # a quick seeded subset of COCO
python evaluate.py --report-only             # rebuild outputs/evaluation/report.md
```

Each training run saves its metrics and settings (`metrics.json` / `summary.json`) and the
`pip freeze` output (`environment.txt`) next to the results. Seeds are fixed for reproducibility
(`--seed` for GTSRB, `--seeds` for the quantum runs). The command-line tools (`scripts\try_clip.py`, `try_detect.py`,
`try_ocr.py` and `try_auto.py`) run the same engines as the app on files you choose.

## Model and data locations

| What | Where | Size |
|---|---|---|
| CLIP weights | `%USERPROFILE%\.cache\huggingface\hub` | ~600 MB |
| Detector and ResNet18 weights | `%USERPROFILE%\.cache\torch\hub\checkpoints` | ~74 MB + ~45 MB |
| EasyOCR weights | `%USERPROFILE%\.EasyOCR\model` | 79 MB text detector + 14 MB (English, Kannada, Telugu) or 205 MB (Devanagari) |
| Trained checkpoints | `models\` | 5.7 MB + 0.1 MB |
| GTSRB, CIFAR-10 | `data\` | ~890 MB |
| COCO val2017 (evaluation only) | `%USERPROFILE%\.cache\qvision\coco`, or `QVISION_EVAL_DATA` | ~836 MB |
| CLIP text-embedding cache | `cache\` | small; safe to delete |

Optional settings go in a `.env` file (copy `.env.example`): offline mode, CPU thread count and
the COCO location. The app needs no API keys.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| `python` opens the Microsoft Store or hangs | Use `py -3.12`, or the venv's own `python.exe`; turn off the "App execution aliases" for python in Windows Settings |
| Install fails with a long-path error | Enable long paths (`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem`, `LongPathsEnabled = 1`) or put the venv in a short path such as `C:\venvs\qvision` |
| `OMP: Error #15 ... libiomp5md.dll already initialized` | Two packages bundle OpenMP. Recreate the venv from `requirements.txt` only (no conda mixing). As a last resort, `$env:KMP_DUPLICATE_LIB_OK="TRUE"` silences it, but can cause wrong results |
| EasyOCR import or load errors after upgrading torch | Reinstall the pinned pair: `pip install -r requirements.txt` |
| Tamil OCR says it is unavailable | Known EasyOCR 1.7.2 issue (its Tamil model does not match its character list); choose another script |
| A model "could not be loaded" offline | Run once with internet so it downloads; afterwards set `HF_HUB_OFFLINE=1` if you want to stay offline |
| Detector weights "look corrupt" | Delete the file the error names; a clean copy downloads automatically |
| Very slow results | Close other heavy apps, plug in the charger (battery mode slows the CPU), or set `QVISION_TORCH_THREADS` |
| Training or evaluation stopped overnight | Windows slept. `evaluate.py` asks Windows to stay awake; `train_quantum.py --resume` continues |
| "No camera could be opened" | Close other apps using the webcam (Teams, Zoom, Camera); allow desktop apps in Windows Settings → Privacy & security → Camera; with several cameras set `QVISION_CAMERA_INDEX=1` in `.env` |
| The Camera photo widget asks for permission or stays blank | Allow camera access in the browser. Browsers only allow cameras on `localhost` or HTTPS, so open the app at `http://localhost:8501` |
| `torch.cuda.is_available()` is `False` on an NVIDIA laptop | Expected: the project uses the CPU build of PyTorch on purpose, so it runs on any machine |

## Limitations

See **[LIMITATIONS.md](LIMITATIONS.md)**. The main ones:
- CLIP can only choose from the labels it is given.
- The detector finds about half of all COCO objects at the default threshold, and undercounts
  groups of six or more people.
- OCR was measured on rendered text, not photographs, and Tamil is unavailable.
- The traffic-sign model expects close-up crops of German signs.
- The hybrid quantum model rejects real photos: it was trained on 32×32 CIFAR images.

## Licences

This project's own code has no licence file yet; add one (for example MIT) before sharing it publicly.

| Component | Licence | Note |
|---|---|---|
| PyTorch | BSD-style (multiple) | |
| torchvision | BSD-3-Clause | Pretrained weights carry the terms of their training data: COCO for the detector, ImageNet for the ResNet18 and detector backbones (ImageNet is for non-commercial research) |
| CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) | MIT (OpenAI CLIP repository) | The Hugging Face model card states no licence |
| Hugging Face transformers, safetensors | Apache-2.0 | |
| EasyOCR (code and models) | Apache-2.0 | |
| PennyLane | Apache-2.0 | |
| Streamlit | Apache-2.0 | |
| Plotly | MIT | |
| OpenCV (headless) | Apache-2.0 | |
| Pillow | MIT-CMU | |
| NumPy, pandas, scikit-learn | BSD-3-Clause | |
| pycocotools | BSD-2-Clause (FreeBSD) | Evaluation only |
| GTSRB dataset | No licence stated on the copy used | Cite Stallkamp et al. (2012); research and education use |
| CIFAR-10 dataset | Listed as "unknown" on the copy used | Cite Krizhevsky (2009) |
| COCO val2017 | Annotations CC BY 4.0; images under their Flickr licences | Evaluation only, not redistributed |

The prompt for this project suggested Fashion-MNIST as an option; it is **not used**. No YOLO or
Ultralytics code is used, so their AGPL-3.0 licence does not apply.

## References

See `docs/report/MCA_REPORT.md` for the full reference list. The core papers:
- Radford et al., 2021: CLIP.
- Ren et al., 2015: Faster R-CNN.
- Howard et al., 2019: MobileNetV3.
- Baek et al., 2019: CRAFT text detection.
- Stallkamp et al., 2012: GTSRB.
- Guo et al., 2017: temperature scaling.
- Mari et al., 2020: hybrid quantum transfer learning.
- Schuld et al., 2020: circuit-centric quantum classifiers.
- Bergholm et al., 2018: PennyLane.
