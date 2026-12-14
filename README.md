#HQPRN
HQPRN is a PyTorch implementation of the Hierarchical Query-Guided Prototype Reconstruction Network for transductive few-shot fine-grained image classification. The model combines multi-scale feature interaction (MFIM) with query-guided prototype refinement using the unlabeled query set of each episode.
Repository layout
Path	Contents
models/	HQPRN, its Conv-4 and ResNet-12 backbones, PRM components, and ablation variants
datasets/ and trainers/	Episodic samplers, image transforms, optimization, and evaluation
experiments/	The original benchmark entry points and the paired Dogs ablation runner
prepare_hqprn_*.py	CUB-Cropped, Stanford Dogs, miniImageNet, and tieredImageNet preparation
eval_hqprn_query_sensitivity.py and eval_hqprn_query_anchor.py	Query-size and class-imbalance experiments and the same-image comparison
train_hqprn_resnet12.py	ResNet-12 training and evaluation on the ImageNet-derived benchmarks
smoke_test.py	CPU forward-pass check with a synthetic episode


The source package includes the implementation and experiment scripts. Benchmark evaluation uses dataset archives and trained checkpoints supplied separately. Checkpoints from the original experiment runs can be placed in the corresponding experiment directory.
Environment
The reference environment uses Linux, Python 3.8, PyTorch 1.11.0, torchvision 0.12.0, and CUDA 11.3. Install a matching PyTorch and torchvision pair for your platform using the PyTorch version guide. CUDA is used by the original training and checkpoint evaluation scripts.
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
Run a CPU smoke test using randomly generated support and query images:
python smoke_test.py --backbone conv4
python smoke_test.py --backbone resnet12
Data preparation
config.yml points to data/ relative to the repository. Dataset preparation uses curl and a writable data directory.
CUB-Cropped and Stanford Dogs
python prepare_hqprn_data.py --dataset cub
python prepare_hqprn_data.py --dataset dogs
The CUB-Cropped script follows the FRN dataset preparation. The Dogs script follows the published DN4 class split. Each dataset directory contains train/, val/, and test/ in class-folder format, with preprocessed val_pre/ and test_pre/ directories for evaluation. Use the dataset split associated with your checkpoint when reproducing a historical run.
miniImageNet and tieredImageNet
For miniImageNet, place Mini-ImageNet-Dataset.zip under data/.downloads/ and run:
python prepare_hqprn_miniimagenet_splits.py
python prepare_hqprn_miniimagenet.py
For the original tieredImageNet archive from the dataset authors, run:
python prepare_hqprn_tieredimagenet.py /path/to/tiered-imagenet.tar
prepare_hqprn_tieredimagenet_mirror.py prepares the separate DeepEMD image distribution. It checks the archive and class lists and resizes images to 84×84. Keep the two image distributions distinct when reporting results.
Train and evaluate HQPRN on CUB-Cropped
The Conv-4 experiment uses a 20-way 5-shot training setup with 15 queries per class, followed by 5-way 1-shot and 5-shot testing with 16 queries per class.
cd experiments/CUB_fewshot_cropped/MPRe/Conv-4
python train.py --opt sgd --lr 0.1 --weight_decay 5e-4 --nesterov \
  --epoch 150 --val_epoch 3 --train_way 20 --train_shot 5 --train_query_shot 15 \
  --train_transform_type 0 --test_shot 1 5 --test_query_shot 16 --pre --gpu 0
train.py selects a checkpoint on validation data and then evaluates it. For evaluation alone, place model_Conv-4.pth in this experiment directory and run:
python test.py
Run the following commands from the repository root.
ResNet-12 benchmarks
python train_hqprn_resnet12.py --dataset mini --dataset-dir data/mini-ImageNet \
  --run-dir experiments/mini_resnet12 --eval-query 15 16
python train_hqprn_resnet12.py --dataset tiered --dataset-dir data/tiered-ImageNet \
  --run-dir experiments/tiered_resnet12 --eval-query 15 16
Query-set sensitivity
Place the chosen CUB-Cropped checkpoint at experiments/CUB_fewshot_cropped/MPRe/Conv-4/model_Conv-4.pth. The script reuses the sampled episode classes and support sets across query conditions.
python eval_hqprn_query_sensitivity.py --dataset cub --episodes 10000 --output runs/cub_sensitivity
python eval_hqprn_query_anchor.py 20261205 --output runs/cub_sensitivity
Paired Dogs QGR ablation
On the published DN4 split, train the two configurations from scratch and evaluate them on shared test episode seeds:
python experiments/dogs_qgr_dn4/run_ablation.py qgr_only
python experiments/dogs_qgr_dn4/run_ablation.py support_mean
python experiments/dogs_qgr_dn4/run_ablation.py summary
Results, per-episode accuracies, and the paired comparison are written under experiments/dogs_qgr_dn4/.
Acknowledgments
See Third-party notices for the upstream projects, references, and license notices.
