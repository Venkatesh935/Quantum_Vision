# data/

Kept in version control:
- `labels/*.json`: the 9 label packs used by General recognition (308 labels after de-duplication).
  Each pack has a `name`, a `description` and a `labels` list; add your own pack in the same format.
- `gtsrb_classes.json`: names of the 43 GTSRB traffic-sign classes.

Downloaded (not in version control):
- `gtsrb/`: GTSRB, fetched by `python training/train_gtsrb.py --download` (~577 MB on disk).
- `cifar10/`: CIFAR-10, fetched by `python training/train_quantum.py --download` (~313 MB on disk).

COCO val2017 for `evaluate.py` is stored outside the project (`%USERPROFILE%\.cache\qvision\coco`)
so that OneDrive does not sync it.
