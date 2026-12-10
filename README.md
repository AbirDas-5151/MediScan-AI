# MediScan-AI: Skin Lesion Classification with Grad-CAM

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Abir9%2Fmediscan--resnet50--ham10000-yellow)](https://huggingface.co/Abir9/mediscan-resnet50-ham10000)
[![Python](https://img.shields.io/badge/Python-3.9+-blue)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-ff4b4b)](app.py)

A Streamlit app that classifies dermoscopic images of skin lesions into the 7 HAM10000 categories and shows a **Grad-CAM** heatmap of the region that drove each prediction.

> **Research and educational demo only.** MediScan is not a medical device and must not be used for diagnosis.

## How it works

1. **Model:** ImageNet-pretrained ResNet-50 with a frozen backbone and a new head (2048 → 512 → 7), trained on [HAM10000](https://doi.org/10.7910/DVN/DBW86T).
2. **Explainability:** Grad-CAM on the last ResNet block (`layer4`) shows where the model looked.
3. **App:** upload an image → predicted class with probabilities for all 7 classes → heatmap → short description of the condition.

Classes: actinic keratoses (akiec), basal cell carcinoma (bcc), benign keratosis-like lesions (bkl), dermatofibroma (df), melanoma (mel), melanocytic nevi (nv), vascular lesions (vasc).

## Quick start

```bash
git clone https://github.com/AbirDas-5151/MediScan-AI.git
cd MediScan-AI
pip install -r requirements.txt
streamlit run app.py
```

The trained weights (~94 MB) are downloaded automatically from the [Hugging Face Hub](https://huggingface.co/Abir9/mediscan-resnet50-ham10000) on first run. To use your own weights, put them at `weights/resnet50_medical.pth` or set `MEDISCAN_WEIGHTS=/path/to/file.pth`.

## Train it yourself

Download HAM10000 (metadata CSV plus the two image folders), then:

```bash
python train.py --metadata data/HAM10000_metadata.csv \
    --images data/HAM10000_images_part_1 data/HAM10000_images_part_2 \
    --epochs 10
```

This saves the weights to `weights/resnet50_medical.pth`, which the app picks up automatically.

## Project structure

```
MediScan-AI/
├── app.py                  # Streamlit app
├── train.py                # training entry point
├── models/train_model.py   # ResNet-50 model and training loop
├── utils/
│   ├── classes.py          # the 7 classes, in model output order
│   ├── dataset_loader.py   # HAM10000 dataset
│   ├── gradcam.py          # Grad-CAM
│   └── weights.py          # loads weights (local file or Hugging Face Hub)
├── disease_info/           # short descriptions shown in the app
└── requirements.txt
```

## Limitations

- No held-out test results yet. HAM10000 is heavily imbalanced (about 67% nevi), so the evaluation to add is balanced accuracy, macro-F1 and a confusion matrix.
- Trained only on dermoscopic images, so phone photos of skin are out of distribution.
- The split is random by image, not by lesion, so images of the same lesion can appear in both train and validation sets.

## Author

**Abir Das** · [LinkedIn](https://www.linkedin.com/in/abirdas-ai) · [Google Scholar](https://scholar.google.com/citations?user=MlEmmggAAAAJ)
