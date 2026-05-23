# Apple Disease Detection using Vision Transformer (ViT)

A deep learning project that classifies apple leaf diseases using Vision Transformer (ViT-B16 / ViT-B32) models with hyperparameter optimization.

## Results

| Model | Pretrained Weights | Activation | Optimizer | Accuracy |
|---|---|---|---|---|
| ViT-B16 | imagenet21k+imagenet2012 | softmax | **SGD** | **94.57%** ✅ best |
| ViT-B16 | imagenet21k | softmax | SGD | 93.48% |
| ViT-B16 | imagenet21k | relu | SGD | 91.30% |
| ViT-B32 | imagenet21k+imagenet2012 | softmax | SGD | 86.96% |
| ViT-B32 | imagenet21k | relu | SGD | 88.04% |

> **Best configuration:** ViT-B16 · imagenet21k+imagenet2012 · softmax · SGD → **94.57% accuracy**

---

## Classes

| Class | Description |
|---|---|
| `Blotch` | Apple scab / blotch disease |
| `Normal` | Healthy apple leaf |
| `Rot` | Apple rot / brown rot disease |

---

## Project Structure

```
apple-disease-vit/
│
├── vit_apple.ipynb          # Main training & evaluation notebook
├── requirements.txt         # Python dependencies
├── dataset/                 # Dataset folder (not tracked by Git)
│   ├── Train/
│   │   ├── Blotch/
│   │   ├── Normal/
│   │   └── Rot/
│   └── Test/
│       ├── Blotch/
│       ├── Normal/
│       └── Rot/
├── best_model.h5            # Saved best model weights (not tracked)
└── README.md
```

---

## Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/abulhasan121/apple-disease-vit.git
cd apple-disease-vit
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare your dataset
Place your dataset in the following structure:
```
dataset/
  Train/  Blotch/  Normal/  Rot/
  Test/   Blotch/  Normal/  Rot/
```
Update the dataset path in the notebook if not using Google Colab + Google Drive.

### 4. Run the notebook
Open `vit_apple.ipynb` in Jupyter or Google Colab and run all cells.

**Google Colab (recommended):**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/apple-disease-vit/blob/main/vit_apple.ipynb)

---

## Model Architecture

```
Input (128×128×3)
    ↓
ViT-B16 / ViT-B32  (pretrained, include_top=False)
    ↓
Flatten
    ↓
Dense(3, activation='softmax')
    ↓
Output: [Blotch, Normal, Rot]
```

- **Image size:** 128 × 128
- **Batch size:** 16
- **Loss:** Categorical Crossentropy
- **Callbacks:** EarlyStopping (patience=100) + ModelCheckpoint

### Data Augmentation (training only)
- Random horizontal & vertical flip
- Random brightness (±0.1)
- Random contrast (0.9–1.1)
- Random saturation (0.9–1.1)

---

## Hyperparameter Optimization

A grid search was performed over:

| Parameter | Values tested |
|---|---|
| Pretrained weights | `imagenet21k`, `imagenet21k+imagenet2012` |
| Activation function | `softmax`, `relu` |
| Model variant | `ViT-B16`, `ViT-B32` |
| Optimizer | `adam`, `SGD` |

**Total combinations:** 16 · Each trained for 5 epochs with early stopping.

---

## Requirements

- Python 3.8+
- TensorFlow 2.x
- vit-keras
- tensorflow-addons
- scikit-learn
- matplotlib, seaborn, pandas, numpy

---

## Citation

If you use this work, please cite:
```
@misc{hasan2025appledisease,
  title   = {Apple Disease Detection using Vision Transformer},
  author  = {Shah Md Abul Hasan},
  year    = {2025},
  url     = {https://github.com/abulhasan121/apple-disease-vit}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
