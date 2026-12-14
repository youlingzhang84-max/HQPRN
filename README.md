# HQPRN Test Scripts

Evaluation entry points for the Hierarchical Query-Guided Prototype Reconstruction Network (HQPRN). The script imports the full model from a local HQPRN checkout and supports Conv-4 and ResNet-12 backbones.

## Setup

Run these commands from the testing repository with the Python environment used by your HQPRN checkout. Pass the path to the checkout with `--hqprn-root`. It should contain `models/MPRe.py` and `datasets/`.

## Full-model smoke test

The smoke test creates a synthetic 5-way episode on CPU and checks both feature branches, finite distances, and the final predictions.

```bash
python hqprn_test.py smoke --hqprn-root ~/code/HQPRN --backbone conv4
python hqprn_test.py smoke --hqprn-root ~/code/HQPRN --backbone resnet12
```

## Evaluate a checkpoint

Pass a checkpoint from the matching HQPRN backbone and a test split organized into one folder per class. The following command runs 10,000 balanced CUB-Cropped episodes with five classes, one labeled support image per class, and 16 unlabeled queries per class.

```bash
python hqprn_test.py evaluate \
  --hqprn-root ~/code/HQPRN \
  --backbone conv4 \
  --checkpoint /path/to/model_Conv-4.pth \
  --test-dir /path/to/CUB_fewshot_cropped/test_pre \
  --preprocessed --way 5 --shot 1 --queries 16 --episodes 10000 --seed 42 --device cuda:0
```

Use `--shot 5` for a 5-shot evaluation. Use `--preprocessed` for already resized test images, such as `test_pre`, and `--transform-type` to select the preprocessing used by the local HQPRN checkout for raw images. Class selection, support selection, and query selection are seeded. The evaluator reports mean episode accuracy and a 95% confidence interval half-width.

## Release scope

This package provides a full-model smoke test and a checkpoint evaluation entry point. The HQPRN checkout, trained checkpoint, and matching test split are inputs supplied by the user for benchmark evaluation.
