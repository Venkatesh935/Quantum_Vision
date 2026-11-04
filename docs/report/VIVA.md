# Likely viva questions, with short answers

Numbers come from `outputs/` (see `outputs/evaluation/report.md`). Learn the reasoning; the
examiners will follow up on it.

**1. What does QVision AI do, in one sentence?**
It analyses an uploaded image with five engines (CLIP recognition, COCO object detection, multilingual
OCR, a traffic-sign CNN and a hybrid quantum classifier), routes the image to the ones that apply, and
reports how reliable each answer is, refusing to answer when it is not.

**2. Your title says "quantum". Does the quantum part make it better?**
No, and the project shows this with a fair test. On 4 CIFAR-10 classes the hybrid model scored
80.02 ± 7.14% over 3 seeds; a classical layer with the same number of parameters scored 89.22 ± 0.68%.
The hybrid was also less stable across seeds. It runs on a simulator on a CPU, so there is no speed-up
either. The contribution is the honest, controlled comparison, not a quantum advantage.

**3. How did you make the quantum vs classical comparison fair?**
- **Same everything else:** identical frozen ResNet18 features, data splits, optimiser, epochs and
  model selection.
- **Matched parameters:** the classical baseline's hidden size was chosen to match the hybrid's
  parameter count (2,096 vs 2,094).
- **Simpler baselines too:** a model with no middle layer and a linear probe.
- **Three seeds:** results are reported as mean ± std, with a paired difference per seed
  (−9.2 ± 7.8 points).

**4. Explain the quantum circuit.**
- **Input:** 512 ResNet18 features are standardised and projected to 4 values, then squashed with
  tanh·π into rotation angles.
- **Circuit:** AngleEmbedding puts those angles on 4 qubits as RY rotations. Two
  StronglyEntanglingLayers apply trainable rotations and CNOT entanglers.
- **Output:** the four ⟨Z⟩ expectation values go to a linear layer that outputs the 4 classes.
- **Training:** gradients come from PennyLane's backpropagation through the simulator.

**5. What did the ablations show?**
- **Qubits:** more qubits made the hybrid worse (2 qubits 74.6%, 6 qubits 58.1%, 8 qubits 42.6%).
  This is consistent with harder optimisation as the circuit grows.
- **Layers:** 3 layers (87.6%) beat 1 (66.3%).
- **Encoding:** amplitude encoding reached 91.0%, but it feeds 16 features and has about four times
  the parameters, so it is not a like-for-like comparison.
- **Variance:** results vary strongly between seeds, so single runs would have been misleading.

**6. How does CLIP recognise things it was never trained on?**
CLIP learned a shared embedding space for images and text from 400 million image–caption pairs. The
app turns each candidate label into prompts ("a photo of a {label}", 8 templates, averaged), embeds
them and the image, and ranks labels by cosine similarity. So it can only pick from the labels it is
given; it cannot name an object that is not in the list.

**7. Why do you show "relative match score" instead of "accuracy" or "probability"?**
The score is a softmax over the given candidates only. With three bad candidates one still gets a high
score. So the app adds a confidence band from the top score, the margin over the second label, the
spread of scores (entropy), the raw similarity, and a "something else" catch-all.
- **On COCO photos:** the top label was right 96.8% of the time in *High* and 56.1% in *Unreliable*.
- **With the wrong label list** (animal photos against vehicle labels): 94.7% were rated *Unreliable*.

**8. How do you stop the system from giving a confident wrong answer on images it does not support?**
Every engine has a rejection rule, tuned on validation data and tested on data it never saw.
- **Traffic signs:** calibrated confidence plus distance to the class centroid. It rejected all 1,000
  synthetic images and 679 of 680 non-sign photo crops.
- **Quantum model:** the same two checks. It accepted 0 of 493 real photos.
- **Auto mode:** it only suggests a mode when that engine's evidence is strong, and it requires CLIP
  to agree before suggesting the quantum model.

**9. What is temperature scaling and why use it?**
Neural networks are often over-confident. Temperature scaling divides the logits by one learned number
T, fitted on validation data, which leaves predictions unchanged but makes the probabilities honest. For
the GTSRB model T = 1.317, and the expected calibration error fell from 0.0139 to 0.0094.

**10. How did you split GTSRB, and why does it matter?**
GTSRB's training set contains tracks of 30 near-identical frames of the same physical sign. A random
split would leak near-duplicates into validation and inflate accuracy. The split keeps whole 30-image
blocks together. The test set is the official, separate one: 97.59% accuracy, macro F1 0.959.

**11. Why did you use Faster R-CNN MobileNetV3 and not YOLO?**
- **CPU:** it is a torchvision model that runs on a CPU in about 0.3 s per photo.
- **Licence:** it is BSD-licensed. Ultralytics YOLO is AGPL-3.0, so a project that distributes
  it, or serves it over a network, generally has to release its own source under the AGPL too.
- **Verifiable:** torchvision publishes its COCO mAP (0.328). This project measured 0.320 on all
  5,000 COCO val2017 photos, which confirms the pipeline is correct.

**12. Your person count: how reliable is it?**
It is an estimate, and the app labels it so. For 1–2 people it is about right (ratio 1.06); for 6 or
more people it finds about 0.87 of them, because overlapping people get missed or merged. Dense crowds
could not be measured at all, because COCO gives no per-person count for them.

**13. How does the OCR handle Indian languages, and how good is it?**
- **Engine:** EasyOCR, with one script model per family (Devanagari for Hindi and Marathi, plus
  Kannada and Telugu), each combined with English. The app blocks invalid combinations.
- **Accuracy:** character error rate on rendered test text was English 0.018, Marathi 0.033,
  Hindi 0.048, Telugu 0.085 and Kannada 0.125.
- **Preprocessing:** it matters a lot. Deskew cut errors on rotated text from 0.333 to 0.026, but
  thresholding raised errors on noisy photos from 0.015 to 0.140, so the options are off by default.
- **Tamil:** it is disabled, because EasyOCR 1.7.2's Tamil model does not load.

**14. What security and privacy measures did you take?**
- **Model sources:** only official ones (Hugging Face pinned to a commit, torchvision, EasyOCR
  releases).
- **Loading:** safetensors for CLIP, and `torch.load(weights_only=True)`, which refuses files that
  contain code. EasyOCR loads its files unsafely, so each one is checked against its published MD5
  and proved safe first.
- **Privacy:** uploads stay in memory, a test checks the disk is unchanged after an analysis, and
  faces are never identified.
- **Enforcement:** a test scans every source file for these rules.

**15. What would you do next?**
- **GPU:** offer an optional GPU path, since the laptop has an RTX 4050.
- **Better models:** fine-tune the detector on Indian street scenes and extend traffic signs to the
  Indian standard.
- **Real data:** evaluate OCR on real photographed signboards, not rendered text.
- **Quantum:** test the hybrid model on real quantum hardware or a noisy simulator, and try data
  where a quantum feature map might plausibly help, instead of natural images.
- **Routing:** replace the hand-set routing rules with a small learned router, trained and
  validated on separate data.
