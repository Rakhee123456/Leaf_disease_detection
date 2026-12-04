# 🌿 Leaf Disease Detection with AI

This deep-learning project looks at a photo of a plant leaf and says which disease it has, or that the leaf is healthy. It uses a **Convolutional Neural Network (CNN)** in PyTorch with **transfer learning**, and trains on the public **PlantVillage** dataset (54,000+ leaf images, 38 classes across 14 crops).

## Features
- Trains on any folder of leaf photos (one sub-folder per class)
- Transfer learning with MobileNetV3, ResNet18 or EfficientNet-B0, or a small CNN trained from scratch
- Data augmentation (flip, rotate, colour jitter) and class weighting for imbalanced data
- Automatic train / validation / test split (70 / 15 / 15, stratified)
- Saves the best model, accuracy/loss curves, a confusion matrix and a per-class report
- Command-line prediction and a **web app** (Gradio) where you upload a photo and get the disease plus basic advice

## Project structure
```
leaf-disease-detection/
├── src/
│   ├── model.py      # model architectures + image transforms
│   ├── train.py      # training + evaluation
│   ├── predict.py    # predict from the command line
│   └── app.py        # web app
├── data/             # your dataset goes here (one folder per class)
├── outputs/          # trained model + reports (created by train.py)
└── requirements.txt
```

## 1. Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the dataset
Download PlantVillage from either source:
- GitHub: https://github.com/spMohanty/PlantVillage-Dataset (use the `raw/color` folder)
- Kaggle: search "PlantVillage dataset"

Copy the class folders you want into `data/`. For example, for potato only:
```
data/Potato___Early_blight/
data/Potato___Late_blight/
data/Potato___healthy/
```
To use all 38 classes, copy every folder from `raw/color`.

Fast way to get only the potato classes with git:
```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git pv
cd pv
git sparse-checkout set raw/color/Potato___Early_blight raw/color/Potato___Late_blight raw/color/Potato___healthy
cd ..
cp -r pv/raw/color/Potato___* data/
```

## 3. Train
```bash
# Recommended: transfer learning (downloads ImageNet weights the first time)
python src/train.py --data data --epochs 10

# Faster / offline: small CNN from scratch
python src/train.py --data data --arch smallcnn --no-pretrained --img-size 128 --epochs 15
```
A GPU is used automatically if one is available. On a normal laptop CPU, the potato dataset takes roughly 1–3 minutes per epoch.

After training, `outputs/` contains:
| File | What it is |
|---|---|
| `leaf_model.pt` | the trained model |
| `training_curves.png` | loss and accuracy per epoch |
| `confusion_matrix.png` | which classes get confused |
| `test_report.txt` | precision / recall / F1 per class |

## 4. Predict
```bash
python src/predict.py my_leaf.jpg
python src/predict.py folder_of_photos/ --top 3
```

## 5. Web app
```bash
python src/app.py
```
Open http://127.0.0.1:7860 and upload a leaf photo. Add `--share` to get a temporary public link you can open on your phone.

## How it works
1. **Pre-processing:** images are resized and normalised. During training they are also randomly flipped, rotated and colour-shifted so the model generalises better.
2. **Model:** a CNN pulls out visual features (spots, colour changes, texture), and a final layer turns them into a probability for each class.
3. **Transfer learning:** the network starts from weights trained on ImageNet (1.2M images), so it already knows edges and textures and only has to learn the leaf diseases.
4. **Training:** AdamW optimiser, cosine learning-rate schedule, cross-entropy loss with class weights. The model with the best validation accuracy is saved.
5. **Evaluation:** the saved model is tested on 15% of images it has never seen.

## Results (demo run)
Small CNN trained from scratch on a 2-core CPU (no GPU, no pretrained weights), 3 potato classes, 96×96 images, 8 epochs (~5 minutes):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Early blight | 1.000 | 0.947 | 0.973 |
| Late blight | 0.949 | 0.993 | 0.971 |
| Healthy | 0.957 | 1.000 | 0.978 |
| **Overall test accuracy** | | | **97.2%** |

The included `outputs/leaf_model.pt` is this demo model. Pretrained models (the default `mobilenet_v3_small`) at 224×224 usually do even better, often 99%+ on PlantVillage.

## Limitations
- PlantVillage photos show a single leaf on a plain background. Photos taken in the field (messy backgrounds, several leaves) are harder, so accuracy there will be lower. Adding your own field photos to the training data helps.
- The model only knows the classes it was trained on. A leaf from another plant will still be forced into one of those classes.
- The treatment advice in the app is general. Confirm any diagnosis with a local agriculture expert.

## Ideas to extend
- Train on all 38 classes
- Add Grad-CAM heatmaps to show which part of the leaf the model looked at
- Export to TensorFlow Lite / ONNX for a mobile app
- Use object detection (YOLO) to find several leaves in one photo
# Leaf_disease_detection
