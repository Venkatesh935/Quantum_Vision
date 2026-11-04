# models/

Checkpoints trained in this project (not in version control; recreate them with the commands below).

| File | Made by | Contents |
|---|---|---|
| `gtsrb_cnn.pt` | `python training/train_gtsrb.py --download` | TrafficSignNet weights, class names, normalisation, temperature, class centroids, rejection thresholds, data split, seed, versions |
| `quantum_hybrid.pt` | `python training/train_quantum.py --download` | Hybrid head weights, circuit settings, feature mean/std, temperature, class centroids, rejection thresholds, data split, seed, versions |

Both are plain dictionaries of tensors, numbers and strings, which the app loads with `torch.load(weights_only=True)`, which
refuses files containing code. Pretrained models (CLIP, the detector, EasyOCR, ResNet18) are not stored
here: they live in the standard caches listed in the main README.
