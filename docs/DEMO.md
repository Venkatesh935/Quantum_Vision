# Demo guide

A 10-minute walkthrough for a project review or viva. The "What you will see" notes are real
outputs of `python scripts/try_auto.py demo_images/*` on the development laptop. Results can
differ slightly on another machine, so rehearse once on yours.

## Before the demo (checklist)

- [ ] Charger plugged in. Battery mode slows the CPU noticeably.
- [ ] `.venv` activated; `python scripts\check_env.py` passes.
- [ ] `python -m pytest -q` passes (shows the examiners the test suite is real).
- [ ] Every model downloaded once: open each mode and analyse any image, so nothing downloads live.
- [ ] Demo images created: `python scripts\make_demo_images.py` (writes `demo_images/`, about 14 files).
- [ ] Optional: switch Wi-Fi off and set `HF_HUB_OFFLINE=1` to show the app works offline.
- [ ] `streamlit run app.py` started and the browser zoomed so the back row can read it.
- [ ] `outputs/evaluation/report.md` and `LIMITATIONS.md` open in another window.

## Script

**1. The idea (1 min).** Show the home screen. "Five engines, one upload, and every answer says how
sure it is. If nothing fits, it says so instead of guessing."

**2. Auto mode on a street photo (1.5 min).** Upload `photo_street.jpg` and click Analyze.
- **What you will see:** Detection is suggested ("person ×6, chair ×1") and General gives "bucket"
  at Medium confidence.
- **Point out:** each suggestion has a reason, and "Not suggested" explains the rest.
- **Talking point:** CLIP's "bucket" is a fair example of open-vocabulary limits; it picks the
  closest of 308 labels.
- Open **Detection** with the button and move the score slider: the boxes re-filter instantly
  without re-running the model. Read the person-count caption aloud: it is an estimate that
  undercounts groups (0.87× for 6+ people in the evaluation).

**3. Traffic signs (1.5 min).** Upload `photo_stop_sign.jpg` in Auto.
- **What you will see:** Traffic is suggested: "a stop sign was detected; the cropped sign is
  recognised as Stop (100% calibrated)".
- Then upload `sign_speed_limit_30.png`: "Speed limit (30 km/h)". Explain the calibrated confidence
  and the reject rule.
- Then, in **Traffic** mode, upload `noise.png`: it is marked *Unsupported*, not forced into a sign.

**4. OCR in Indian languages (2 min).** Upload `text_hi.png` in Auto.
- **What you will see:** OCR is suggested because there are "2 text-like regions … probably another
  script". The quick check only reads English, and it says so.
- Open **OCR**, choose *Hindi*, Analyze: the text appears with boxes and confidence. Repeat with
  `text_te.png` and *Telugu*.
- **Talking point:** show the preprocessing toggles, and say that deskew fixes rotated text but
  thresholding hurts noisy photos (from the evaluation).

**5. The quantum experiment (2 min).** Upload `cifar_automobile.png` in Auto.
- **What you will see:** Quantum is suggested: "The hybrid model says automobile (98% calibrated)
  and CLIP agrees (car)".
- Upload `cifar_cat.png`: nothing is suggested, because the hybrid model said "cat" but CLIP did not
  confirm it.
- Upload `photo_cat.jpg` in **Quantum** mode: *Out of scope*. The sidebar note explains why: the
  model was trained on 32×32 CIFAR images and accepted 0 of 86 real photos of its classes.
- After a Quantum-mode analysis, open the **Details** tab to show the circuit diagram. Then open
  **Evaluation**: hybrid
  80.02 ± 7.14% vs classical 89.22 ± 0.68%. "The fair comparison is the result: the quantum layer did
  not help, and the project reports that."

**6. Evaluation and honesty (1 min).** In the **Evaluation** tab:
- **Benchmarks:** detector mAP 0.320 (published 0.328) and CLIP CIFAR-10 89.2% (published 91.3%).
  These show the pipelines are correct.
- **OCR:** the error-rate table by language.
- **Limitations:** finish on `LIMITATIONS.md`.

## If something goes wrong

| Symptom | Quick recovery |
|---|---|
| A model starts downloading | Wait (the size is shown), or switch to a mode already loaded and come back |
| Everything is slow | Plug in the charger; close the browser's other tabs |
| An error card appears | Read its "What to do next" line aloud: every failure gives a next step by design |
| The app froze | Stop with Ctrl+C and run `streamlit run app.py` again; models load from the cache in seconds |

## Screenshots for the report

`docs/screenshots/01_home.png` was captured automatically. Take the others during a rehearsal
(Win + Shift + S) and save them in `docs/screenshots/`:

1. `02_auto_street.png`: Auto results for `photo_street.jpg`, showing suggestions with reasons.
2. `03_detection.png`: Detection with boxes and the person-count caption.
3. `04_traffic_stop.png`: Traffic result for the stop-sign photo.
4. `05_ocr_hindi.png`: OCR in Hindi with boxes and confidences.
5. `06_quantum_in_scope.png` and `07_quantum_out_of_scope.png`.
6. `08_evaluation.png`: the Evaluation tab.
7. `09_error_card.png`: for example Tamil OCR, to show a clear error with a next step.

Screenshots of `demo_images/` contain dataset images (COCO, CIFAR-10, GTSRB). They are fine in an
academic report with the datasets cited, but do not publish the image files themselves.
