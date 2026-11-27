# Solar Panel Fault Classification

Transfer-learning experiments for binary and six-class solar panel fault classification. The repository includes staged Jupyter notebooks, shared training code, evaluation metrics, and Grad-CAM visualizations.

## Experiments

The notebooks under `notebooks/` cover VGG16, ResNet50, Xception, MobileNetV3, EfficientNet-B0, a U-Net encoder classifier, and a ViT-EfficientNet hybrid for binary and multiclass tasks.

Shared code:

- `models.py`: model registry and hybrid architecture
- `run_experiment.py`: train and evaluate one model
- `run_all.py`: run a model comparison matrix
- `train_binary_vgg.py`: binary VGG16 head training and fine-tuning
- `visuals.py`: training curves, confusion matrices, and Grad-CAM

## Setup

Use Python 3.10 or newer. Install dependencies from this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch may need a platform-specific install command for GPU support; see the official PyTorch installation selector if CUDA is required.

## Dataset

Image datasets are not included in this repository. Obtain them from their authorized source and place them in this directory using the expected split and class-folder structure.

- `multi_class_dataset_chaitanya/`: `train`, `val`, and `test`, each containing `Bird-drop`, `Clean`, `Dusty`, `Electrical-damage`, `Physical-Damage`, and `Snow-Covered`.
- `binary_dataset/`: binary experiment data. Training and validation use the six original class folders; the test split may use `Clean` and `Fault` folders.

The multiclass dataset is the default for `run_experiment.py`; pass `--dataset` to use another location. Binary runs map `Clean` to class 0 and the fault classes to class 1.

## Run

```powershell
python run_experiment.py --task binary --model vgg16 --dataset binary_dataset --epochs 10
python run_experiment.py --task multiclass --model hybrid_vit_effnet --dataset multi_class_dataset_chaitanya --epochs 15
python run_all.py --task binary --epochs 10
```

Training outputs are written to `results/<task>/<model>/` and are intentionally excluded from version control. Pretrained backbone weights may be downloaded by the model library on first run.

The U-Net entry is an encoder classifier, not a segmentation model; the datasets do not include pixel-level masks. For defensible evaluation, keep the test set out of model selection and hyperparameter tuning.

## Data and Model Rights

Confirm that you have permission to use and redistribute any dataset, pretrained weights, figures, or papers before publishing them. This repository does not include those assets.
