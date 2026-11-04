# QVision AI: Hybrid Quantum Image Intelligence

*MCA project report material.* Every result below comes from a file in `outputs/`; the file is named
next to each table. Adapt the wording to your university's report template.

## Abstract

QVision AI is a CPU-only Streamlit application that analyses an image with five complementary engines:
- **General recognition:** open-vocabulary recognition with CLIP ViT-B/32.
- **Object detection:** detection of the 80 COCO classes with Faster R-CNN MobileNetV3-Large FPN.
- **OCR:** English and Indian-language text with EasyOCR.
- **Traffic signs:** a convolutional network trained in this project on GTSRB.
- **Hybrid quantum:** a classifier that feeds ResNet18 features through a 4-qubit variational
  circuit simulated with PennyLane.

An automatic router runs quick checks with every engine and suggests the analyses that apply, with
reasons. A central design goal is *honest output*: each engine reports calibrated or banded confidence,
and unsupported inputs are rejected instead of being forced into a label.

On public benchmarks the pretrained engines reproduce their published accuracy:
- **Detection:** COCO mAP 0.320 against a published 0.328.
- **CLIP:** CIFAR-10 zero-shot accuracy 89.2% against a published 91.3%.

The trained traffic-sign model reaches 97.59% test accuracy, and 99.81% on the 89.4% of images it
accepts.

The hybrid quantum classifier was compared with parameter-matched classical baselines over three seeds:
- **Hybrid:** 80.02 ± 7.14%.
- **Classical:** 89.22 ± 0.68%.

So in this setting the quantum layer offers neither an accuracy nor a speed advantage, and the report
presents that negative result as a finding.

## 1. Problem statement

People increasingly need one tool that can say what is in a photo, read the text in it (often in
Indian languages), count people, or recognise a road sign. Two problems make this hard:
1. **No single model handles every kind of image.** General classifiers are confidently wrong
   outside their training data.
2. **Hybrid quantum–classical models are widely promoted,** but often reported without fair classical
   baselines.

The project builds a multi-engine image analyser that is transparent about uncertainty, and measures,
under controlled conditions, whether a variational quantum layer helps image classification.

## 2. Objectives

1. Combine open-vocabulary recognition, object detection, multilingual OCR and traffic-sign
   classification in one application that runs on an ordinary laptop CPU.
2. Report confidence honestly: calibrate where possible, band where not, and reject unsupported inputs.
3. Route each image automatically to the analyses that apply, with a stated reason and a manual override.
4. Build a hybrid CNN–quantum classifier and compare it fairly with classical models (matched
   parameters, ablations, multiple seeds).
5. Evaluate every engine on public benchmarks, and record the limitations.

## 3. Literature notes

| Work | Relevance to this project |
|---|---|
| Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML | Contrastive image–text pre-training on 400M pairs; enables zero-shot recognition from text prompts. Used for general recognition; its prompt-ensembling idea is reused. |
| Ren et al. (2015), *Faster R-CNN*, NeurIPS | Two-stage detector with a region proposal network; the basis of the detector used. |
| Howard et al. (2019), *Searching for MobileNetV3*, ICCV; Lin et al. (2017), *Feature Pyramid Networks*, CVPR | Efficient backbone and multi-scale features that make detection practical on a CPU. |
| Lin et al. (2014), *Microsoft COCO*, ECCV | The 80-class detection benchmark used for training (by torchvision) and evaluation (here). |
| Baek et al. (2019), *Character Region Awareness for Text Detection* (CRAFT), CVPR; Shi et al. (2017), *An End-to-End Trainable Neural Network for Image-based Sequence Recognition* (CRNN), TPAMI | Text detection and recognition approaches behind EasyOCR. |
| Stallkamp et al. (2012), *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*, Neural Networks | The GTSRB dataset and its track structure, which motivates the block-wise validation split. |
| Guo et al. (2017), *On Calibration of Modern Neural Networks*, ICML | Shows modern networks are over-confident; temperature scaling and ECE, used for both trained models. |
| Hendrycks & Gimpel (2017), *A Baseline for Detecting Misclassified and Out-of-Distribution Examples*, ICLR | Maximum softmax probability as a rejection signal; combined here with a feature-distance check. |
| He et al. (2016), *Deep Residual Learning*, CVPR | ResNet18, the frozen feature extractor for the hybrid model. |
| Mari et al. (2020), *Transfer learning in hybrid classical-quantum neural networks*, Quantum 4, 340 | The "classical features → variational circuit" design this project's hybrid model follows. |
| Schuld et al. (2020), *Circuit-centric quantum classifiers*, Phys. Rev. A 101, 032308 | Strongly entangling layers used as the trainable circuit. |
| McClean et al. (2018), *Barren plateaus in quantum neural network training landscapes*, Nat. Commun. 9, 4812 | Explains why deeper and wider random circuits become hard to train; relevant to the qubit ablation. |
| Bergholm et al. (2018), *PennyLane: Automatic differentiation of hybrid quantum-classical computations*, arXiv:1811.04968 | The framework used to simulate and differentiate the circuit. |
| Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images* (tech. report) | CIFAR-10, used for the quantum experiments and the CLIP zero-shot check. |

## 4. System architecture

```mermaid
flowchart LR
    U[Upload] --> P[Validation and quality checks]
    P --> R{Mode or Auto router}
    R --> C[CLIP recognition]
    R --> D[Object detection]
    R --> O[OCR]
    R --> T[Traffic-sign CNN]
    R --> Q[Hybrid quantum]
    C & D & O & T & Q --> UI[Result cards, charts, warnings]
    M[(Model registry: lazy, verified loading)] -.-> C & D & O & T & Q
    E[(Saved evaluation files)] --> UI
```

- **Presentation:** Streamlit (`app.py`) with a custom dark theme and accessible colours
  (WCAG-checked contrast).
- **Engines:** one module per engine under `src/`, each returning a typed result object
  (`src/results.py`).
- **Model registry:** loads each model once, from official sources only, with safe deserialisation,
  and turns every failure into a message with a next step.
- **Configuration:** every threshold lives in `config.py`, so the UI, tests and documentation agree.
- **Training and evaluation:** `training/`, `evaluation/`, `evaluate.py` and `scripts/`.

## 5. Methodology

### 5.1 Input handling
- **Validation:** files are checked by content, not by extension. Corrupt, empty, oversized
  (> 10 MB or > 36 megapixels) and unsupported files are rejected with a next step.
- **Preparation:** EXIF orientation is applied, metadata is stripped, and very large images get a
  working copy.
- **Quality warnings:** blank images (grey-level standard deviation < 4) and blurry images (variance
  of the Laplacian < 60) get warnings.

### 5.2 General recognition (CLIP)
- **Prompts:** each label is embedded with 8 prompt templates, averaged, and cached on disk.
- **Catch-all:** a "something else" label lets the model decline.
- **Confidence bands** (High, Medium, Low, Unreliable) come from documented rules on:
  - the top score (above 0.70 for High, 0.45 for Medium);
  - the margin over the second label (0.40, 0.15);
  - the normalised entropy (Unreliable above 0.85);
  - the raw cosine similarity (Unreliable below 0.24).

### 5.3 Object detection
- **Model:** torchvision's COCO-trained Faster R-CNN MobileNetV3-Large FPN returns permissive raw
  boxes once.
- **Filtering:** the user's score and overlap sliders re-filter those boxes instantly with
  per-class non-maximum suppression, without re-running the network.
- **Person count:** labelled as an estimate.

### 5.4 OCR
- **Languages:** EasyOCR, with one script model per language family, each combined with English.
- **Preprocessing (optional):** upscaling, grayscale, adaptive thresholding, and deskew via a
  projection-profile angle search.
- **Weight safety:** each EasyOCR weight file is checked against its published MD5 and safe-load
  tested before use.

### 5.5 Traffic signs (trained here)
- **Model:** a 1.48M-parameter CNN on 48×48 images.
- **Data:** GTSRB, with a block-wise validation split that keeps 30-frame tracks together, 22,530
  training and 4,110 validation images, and class-weighted sampling.
- **Training:** augmentation without flips (flips change a sign's meaning), 12 epochs, best epoch
  chosen on validation.
- **Calibration:** temperature scaling (T = 1.317).
- **Rejection:** calibrated confidence plus cosine distance to the class centroid, each tuned to
  accept 95% of validation images.

### 5.6 Hybrid quantum classifier (trained here)
- **Features:** a frozen ImageNet ResNet18 turns each 224×224 image into 512 features, cached once.
- **Hybrid head:** standardise → linear layer to 4 values → tanh·π → AngleEmbedding (RY) on 4 qubits
  → 2 StronglyEntanglingLayers → ⟨Z⟩ on each qubit → linear layer to 4 classes.
- **Simulator:** PennyLane `default.qubit` with exact backpropagation.
- **Baselines:** a classical head with a matched parameter count (tanh hidden layer), a model with no
  middle layer, and a linear probe.
- **Data:** 8,000 training and 2,000 validation images from the official training split; all 4,000
  official test images of airplane, automobile, cat and dog.
- **Training:** Adam with a cosine schedule, 20 epochs, seeds 0, 1 and 2.
- **Ablations:** qubit count, layers, encoding and entangler.

### 5.7 Auto routing
Quick checks reuse the real engines, so a check's output *is* the result shown. Pure, unit-tested rules
then decide what to suggest:
- **OCR:** readable English text, or text-like regions covering at least 10% of the image.
- **Detection:** people, vehicles or animals, or at least 3 objects.
- **General:** CLIP confidence of High or Medium.
- **Traffic:** an accepted sign, either the whole image or a crop around a detected stop sign.
- **Quantum:** an accepted prediction that CLIP also agrees with.

### 5.8 Evaluation protocol
- **Detection:** COCO val2017 from the official host, all 5,000 images, scored with pycocotools.
- **CLIP:** CIFAR-10 test (all 10,000 images) for a published comparison; 1,970 COCO photos to check
  the confidence bands; a deliberately wrong label list to check rejection.
- **OCR:** 6 sentences per language rendered with correct script shaping (Microsoft Edge), under
  6 damage conditions × 3 preprocessing settings.
- **Routing:** 493 random COCO photos, 69 stop-sign photos and 75 text images.
- **Upload checks:** all 5,000 photos, plus blurred and blank variants.
- **Speed:** median of repeated runs on the same laptop CPU.

## 6. Results

### 6.1 Pretrained engines [outputs/evaluation/*.json]

| Engine | Benchmark | This project | Published |
|---|---|---|---|
| Detector | COCO val2017 box mAP (5,000 images) | **0.320** | 0.328 (torchvision) |
| CLIP | CIFAR-10 zero-shot top-1 (10,000 images) | **89.2%** | 91.3% (Radford et al., 18 templates) |
| CLIP | COCO photos: top label names an annotated object (1,970) | **85.4%** | – |

CLIP's answers were right this often in each confidence band:

| Band | COCO photos | CIFAR-10 |
|---|---|---|
| High | 96.8% | 96.5% |
| Medium | 80.2% | 70.2% |
| Low | 64.8% | 49.8% |
| Unreliable | 56.1% | 55.0% |

OCR character error rate, all conditions pooled:

| Language | Mean CER | Lines read exactly |
|---|---|---|
| English (print) | 0.018 | 93.5% |
| Marathi | 0.033 | 83.3% |
| Hindi | 0.048 | 70.4% |
| Telugu | 0.085 | 56.5% |
| Kannada | 0.125 | 25.0% |
| English, handwriting-style font | 0.115 | 28.7% |

Effect of OCR preprocessing (mean CER, all languages):

| Condition | None | Upscale + deskew | + threshold |
|---|---|---|---|
| Rotated 7° | 0.333 | **0.026** | 0.031 |
| Small text | 0.168 | **0.016** | 0.033 |
| Noisy JPEG | **0.015** | 0.035 | 0.140 |
| Clean | **0.023** | 0.032 | 0.065 |

### 6.2 Traffic-sign CNN [outputs/gtsrb/metrics.json]

| Metric | Value |
|---|---|
| Test accuracy (12,630 official test images) | 97.59% |
| Macro F1 | 0.959 |
| Expected calibration error, before → after temperature scaling | 0.0139 → 0.0094 |
| Share of test images accepted | 89.4% |
| Accuracy on accepted / rejected images | 99.81% / 79.0% |
| Synthetic images accepted (should be 0) | 0 of 1,000 |

### 6.3 Hybrid quantum vs classical [outputs/quantum/summary.json]

| Model (4 CIFAR-10 classes) | Parameters | Test accuracy, mean ± std (3 seeds) |
|---|---|---|
| Hybrid, 4 qubits, 2 layers | 2,096 | 80.02 ± 7.14% |
| Classical, matched parameters | 2,094 | 89.22 ± 0.68% |
| No middle layer | 2,072 | 90.68 ± 0.49% |
| Linear probe | 2,052 | 90.94 ± 0.23% |

Paired difference (hybrid − classical, per seed): **−9.2 ± 7.8 points**.

| Ablation | Hybrid accuracy |
|---|---|
| 2 / 6 / 8 qubits | 74.65% / 58.09% / 42.58% |
| 1 / 3 layers | 66.26% / 87.59% |
| RX encoding | 67.46% |
| Amplitude encoding (8,252 parameters, not like-for-like) | 90.96% |
| Basic entangler / the project's original circuit | 58.83% / 69.73% |

Simulation cost [outputs/quantum/benchmark.json]: one training step took 7.5 ms with 2 qubits and
82.9 ms with 10 qubits, against under 1 ms for the classical twin.

### 6.4 Auto routing [outputs/evaluation/routing.json]

| Check | Data | Result |
|---|---|---|
| OCR suggested for Indian-script text | 60 rendered Hindi, Marathi, Telugu and Kannada images | 86.7% (single lines and two-line pages 100%; a line pasted onto a photo 66.7%) |
| OCR suggested for English text | 15 rendered images | 100% |
| OCR suggested on random photos | 493 COCO photos | 12.6% (readable English text was present in 12.0%) |
| Detection suggested when people, vehicles, animals or ≥ 3 objects are annotated | 406 photos | 98.0% |
| Traffic suggested for photos containing a stop sign | 69 photos | 50.7% |
| Traffic suggested on random photos | 493 photos | 0.2% |
| Quantum model accepted real photos of its own classes | 86 photos (7 airplanes, 49 cars, 15 cats, 15 dogs) | 0 |
| Nothing suggested | 493 photos | 5.3% |

Two threshold decisions came from this evaluation:
1. **Text-region rule:** changed from 2 fragments covering 8% to 1 fragment covering 10%. It found
   38% of the Indian-script text before the change and 87% after, with no extra suggestions on photos.
2. **General recognition:** Auto now suggests it only for High or Medium confidence. Those bands
   cover 54.3% of COCO photos but only 11.4% of meaningless synthetic images.

Both thresholds were chosen on the same data they are reported on.

### 6.5 Upload checks [outputs/evaluation/quality.json]
- **False warnings:** 0.0% blank and 0.4% blurry on 5,000 ordinary photos.
- **Detection:** all copies blurred with radius ≥ 2 were flagged, as were all blank variants.

## 7. Discussion

- **The pretrained engines work as published.** Reproducing published accuracy (0.320 vs 0.328 mAP;
  89.2% vs 91.3%) confirms that the pipelines (preprocessing, prompts, box filtering) are correct.
  The small gaps match known differences: 8 prompt templates instead of 18, and a slightly different
  duplicate-box removal.
- **Confidence information is useful but imperfect.** The CLIP bands separate right from wrong answers
  well on real photos, from 96.8% correct in *High* to 56.1% in *Unreliable*. OCR confidence is only
  weakly related to errors (Spearman −0.29). So the app presents confidence as advice, not a guarantee.
- **The quantum result is negative.** In this setting the variational circuit adds noise and
  instability, not accuracy. On a classical simulator a training step is about 20× slower than the
  classical twin at 4 qubits (15.5 ms vs 0.76 ms) and about 270× slower at 10 qubits. More qubits made results worse. That is consistent with known trainability problems (barren
  plateaus) and with the bottleneck of squeezing 512 features into 4 rotation angles. This does not
  show that quantum machine learning cannot help elsewhere. It shows that adding a quantum layer is not
  automatically an improvement, and that fair baselines are needed to tell.
- **Domain shift is the main practical risk.** The traffic-sign and quantum models perform well on
  their own benchmarks and poorly or not at all on real photographs. Their rejection rules make that
  failure safe (no confident wrong answers) rather than invisible.

## 8. Limitations

See `LIMITATIONS.md` for the complete, sourced list. In summary:
- **CLIP:** chooses only among the labels it is given.
- **Detector:** finds about half of all objects at the default threshold and undercounts groups.
- **OCR:** measured on rendered text only; Tamil is unavailable.
- **Traffic signs:** the model expects close-up crops of German signs.
- **Hybrid quantum:** rejects real photos.
- **Routing:** its rules were tuned on the same data they are evaluated on.

## 9. Future work

1. An optional GPU path (the development laptop has an RTX 4050), keeping CPU as the default.
2. A traffic-sign model for Indian road signs, trained on an Indian sign dataset.
3. OCR evaluation on real photographed signboards, and support for Tamil once EasyOCR fixes its model.
4. A learned router, trained and validated on separate held-out data.
5. Quantum experiments on noisy simulators or real hardware, and on data with structure that suits
   quantum feature maps.

## 10. Conclusion

QVision AI shows that a useful, honest image-analysis tool can be built from open models on a laptop
CPU, provided each component reports its uncertainty and refuses unsupported inputs. Its controlled
experiment finds that, for natural-image classification on a simulator, a hybrid quantum layer
underperforms simple classical baselines; the project reports this as measured.

## References

1. Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. *ICML*.
2. Ren, S., He, K., Girshick, R., Sun, J. (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. *NeurIPS*.
3. Howard, A. et al. (2019). Searching for MobileNetV3. *ICCV*.
4. Lin, T.-Y. et al. (2017). Feature Pyramid Networks for Object Detection. *CVPR*.
5. Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. *ECCV*.
6. Baek, Y. et al. (2019). Character Region Awareness for Text Detection. *CVPR*.
7. Shi, B., Bai, X., Yao, C. (2017). An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition. *IEEE TPAMI*.
8. Stallkamp, J. et al. (2012). Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks*.
9. Guo, C. et al. (2017). On Calibration of Modern Neural Networks. *ICML*.
10. Hendrycks, D., Gimpel, K. (2017). A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. *ICLR*.
11. He, K. et al. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
12. Mari, A. et al. (2020). Transfer learning in hybrid classical-quantum neural networks. *Quantum*, 4, 340.
13. Schuld, M. et al. (2020). Circuit-centric quantum classifiers. *Physical Review A*, 101, 032308.
14. McClean, J. R. et al. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications*, 9, 4812.
15. Bergholm, V. et al. (2018). PennyLane: Automatic differentiation of hybrid quantum-classical computations. arXiv:1811.04968.
16. Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. Technical report, University of Toronto.
