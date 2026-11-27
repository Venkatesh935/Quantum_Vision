# Limitations

What QVision AI cannot do, and what its evaluation does not prove. Every number here comes
from a result file in `outputs/` (named in brackets); `outputs/evaluation/report.md` has the full tables.

## Scope

- **No system recognises every image.** QVision AI combines five narrow engines. Anything outside
  them is reported as *uncertain*, *unsupported* or *out of scope*, never forced into a label.
  On 493 random COCO photos, Auto mode suggested nothing for 5.3% [evaluation/routing.json].
- **People are detected, never identified.** The detector outputs the class "person" only. There is
  no face recognition, and none should be added.
- **CPU only.** Every result and timing was measured on a laptop CPU with the CPU build of PyTorch.
  The machine has an NVIDIA RTX 4050 that the app does not use.

## General recognition (CLIP ViT-B/32)

- **It only chooses among the labels it is given** (308 in the built-in packs, plus custom labels).
  Scores are *relative match scores* across those labels, not probabilities that a label is true.
- **Accuracy is good but not perfect.** CIFAR-10 zero-shot top-1 is 89.2%, against a published 91.3%
  that used 18 prompt templates where the app uses 8. On 1,970 COCO photos, the top label names an
  annotated object 85.4% of the time [evaluation/clip.json].
- **The confidence bands are informative, not guarantees.** On COCO photos the answer was right
  96.8% of the time in *High*, 80.2% in *Medium*, 64.8% in *Low* and 56.1% in *Unreliable*.
  On CIFAR-10, *Unreliable* (55.0%) scored slightly above *Low* (49.8%): the bands are not perfectly
  ordered on tiny 32×32 images.
- **The "weak similarity" floor (0.24) has a cost.** When the label list has no right answer (animal
  photos against the Vehicles pack), it flags 94.0% of them, but it also flags 9.3% of genuine
  vehicle photos. With all label packs it flags 11.4% of ordinary photos; those were right only
  58.9% of the time, against 88.5% for the rest.
- **Meaningless images are not always caught.** Of 350 synthetic images (noise, gradients, stripes,
  checkerboards and similar), 56.9% were rated *Unreliable* with all packs. Stripes (20%),
  checkerboards (2%) and smooth "cloudy" noise (22%) mostly were not. The similarity floor itself
  caught none of them.

## Object detection (Faster R-CNN MobileNetV3-Large FPN, COCO)

- **It detects only the 80 COCO classes.** Anything else is invisible, or occasionally mislabelled
  as a similar COCO class, especially on art and graphics.
- **About half of all objects are missed at the default setting.** mAP on all 5,000 COCO val2017
  photos is 0.320 (torchvision publishes 0.328). At the default 0.5 score threshold, 61.6% of boxes
  are correct and 52.1% of annotated objects are found. Small objects are hardest (AP 0.118 vs
  0.499 for large) [evaluation/detection.json].
- **Person counts are estimates that undercount groups.** The ratio of estimated to true count is
  1.06 for 1–2 people, 0.96 for 3–5, 0.87 for 6–10 and 0.86 for 11 or more. COCO gives no
  per-person count for its 227 "crowd" photos, so dense crowds were not measured at all.

## OCR (EasyOCR)

- **Measured on rendered text, not photographs.** Six sentences per language were drawn by
  Microsoft Edge in the Nirmala UI font, then damaged six ways. Real signs, varied fonts, curved or
  perspective text and real handwriting will do worse [evaluation/ocr.json].
- **Accuracy differs by script.** Mean character error rate over all conditions: English 0.018,
  Marathi 0.033, Hindi 0.048, Telugu 0.085, Kannada 0.125. Even on clean text, Kannada (0.063) and
  Telugu (0.049) are not error-free.
- **No real handwriting was tested.** The handwriting-style *font* (Ink Free) gave 0.115, and only
  28.7% of its lines were read exactly.
- **Preprocessing helps one problem and hurts another.** Deskew fixes rotated text (0.333 → 0.026)
  and upscaling fixes small text (0.168 → 0.016), but thresholding badly hurts noisy JPEGs
  (0.015 → 0.140). That is why the options are off by default and chosen per image.
- **Confidence is only a weak warning signal.** Reads with mean confidence ≥ 0.5 averaged CER 0.055,
  against 0.148 below 0.5 (Spearman −0.29). A confident read can still be wrong.
- **Tamil is unavailable.** EasyOCR 1.7.2's Tamil model fails to load (a 143 vs 127 character
  mismatch inside EasyOCR), so the app explains this instead of running it.
- **Small changes in the input can shift results.** A one-pixel change in the margin of the test
  images moved Hindi's error rate from 0.041 to 0.048 between two runs.

## Traffic signs (GTSRB CNN, trained in this project)

- **It recognises 43 German sign types, from close-up crops.** On the GTSRB test set: 97.59%
  accuracy, macro F1 0.959; 89.4% of images accepted, with 99.81% accuracy on those
  [gtsrb/metrics.json].
- **Real street photos are much harder.** In Auto mode, a detected stop sign was cropped and passed
  to this model for 69 COCO photos; it was suggested for 50.7% of them [evaluation/routing.json].
  COCO stop signs are often small, angled or partly hidden.
- **Indian road signs were not tested.** The model knows only the 43 GTSRB sign types.

## Hybrid quantum classifier

- **It is a teaching and research component, not a better classifier.** On 4 CIFAR-10 classes it
  scored 80.02 ± 7.14% over 3 seeds, against 89.22 ± 0.68% for a parameter-matched classical layer.
  The paired difference is −9.2 ± 7.8 points [quantum/summary.json].
- **No quantum speed-up exists here.** The circuit is simulated on a CPU, and simulation cost grows
  with qubit count [quantum/benchmark.json].
- **It rejects real photos.** It was trained on 32×32 CIFAR images. It accepted 0 of 493 random COCO
  photos, including 0 of 86 showing its own classes: 7 airplanes, 49 cars, 15 cats and 15 dogs
  [evaluation/routing.json]. So Auto mode never suggested it.
- **Within CIFAR it over-accepts look-alikes.** It accepted 66.4% of 1,200 test images from the
  other six CIFAR classes [quantum/summary.json]. This is why Auto mode requires CLIP to agree.

## Auto routing

- **Rules, not a learned model.** Thresholds are in `config.py`. The text-region rule (1 fragment,
  10% of the image) was re-chosen in Phase 9 on the same data it is reported on (60 rendered
  Indian-script images and 493 COCO photos), with no held-out set. Indian-script text was found in
  86.7% of those images: all single lines and two-line pages, but only 66.7% of lines pasted onto
  a photo.
- **The quick text check reads English only.** It can only say that text in another script is
  probably present, so the user must open OCR mode and choose the script. On a sign close-up, the
  sign's own digits look like such text; Auto ignores that region when the whole image is an
  accepted traffic sign. This rule came from one demo image, not from the evaluation set.
- **General recognition is suggested only for High or Medium confidence.** This was decided from the
  CLIP results: those two bands cover 54.3% of COCO photos but only 11.4% of meaningless synthetic
  images (adding Low would cover 43.1%). As a result, General was suggested for 50.7% of random
  COCO photos; low-confidence guesses are listed under "Not suggested" with the reason.
- **Detection is suggested liberally.** It was suggested for 34.5% of the 87 photos without a large
  person, vehicle, animal or group of objects. Of those 30 photos, 14 had a smaller person, vehicle
  or animal annotated (counted from evaluation/routing_items.csv).
- **Auto is the slowest mode.** It runs every engine: median 1,429 ms per image in the final run.
  Two runs on the same 637 images on the same laptop gave medians of 1,002 ms and 1,429 ms, so treat
  any single timing as approximate.

## Camera

- **Live detection is slow on a CPU.** The detector took about 0.3 s per 640×480 webcam frame
  (3.1 frames per second, measured once on the development laptop). The live view refreshes every
  0.5 s, so it shows about 2 frames per second. Fast motion is missed between frames.
- **Live camera uses the computer running the app.** It reads that machine's webcam through
  OpenCV, so it only makes sense when the browser and the app are on the same computer. From a
  phone or another computer, use **Camera photo**, which uses the browser's own camera.
- **The live view is not evaluated separately.** Its accuracy is the detector's
  (see Object detection above), on whatever the webcam sees.

## Upload checks

- **The blank and blur thresholds were checked on 5,000 real photos.** They gave 0.0% blank and
  0.4% blurry warnings. Every copy blurred with radius ≥ 2 was flagged, but only 19.7% at radius 1
  [evaluation/quality.json]. Some flagged photos are genuinely soft, so "blurry" is advice, not a
  verdict.

## About the evaluation itself

- **Datasets.** COCO val2017 came from the official host. GTSRB and CIFAR-10 came from Hugging Face
  copies (`tanganke/gtsrb`, `uoft-cs/cifar10`, pinned to commits), because the official servers were
  unreachable or too slow; their counts and class order were checked against the official datasets.
- **Speeds are for this laptop only.** The benchmark's synthetic 640×480 image took 181 ms in the
  detector, but real COCO photos took a median of 303 ms [benchmarks/latency.json,
  evaluation/detection.json]. Part of the OCR evaluation ran on battery power, so its timings are
  pessimistic; its accuracy is unaffected.
- **Single runs, no confidence intervals.** The pretrained engines were evaluated once; their
  results are deterministic for these inputs. Only the trained models (GTSRB, quantum) report
  variation, and only the quantum model used several seeds.
