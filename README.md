# Deep Learning with Keras: LSTM & CNN

> Master's in AI coursework — two deep learning exercises using TensorFlow/Keras

This notebook covers two canonical deep learning tasks: **time series forecasting with LSTM** and **image classification with CNN**, both implemented and documented end-to-end.

---

## Exercise 1 — LSTM for Time Series Forecasting

**Task:** Predict daily minimum temperatures using a sliding window of 30 past days.

**Dataset:** Daily Minimum Temperatures in Melbourne (1981–1990), ~3,650 records.

**Approach:**
- MinMax normalisation (fit on train only, to avoid data leakage)
- Sliding window restructuring into 3D LSTM format `[samples, timesteps, features]`
- Two stacked LSTM layers with Dropout regularisation
- EarlyStopping callback to prevent overfitting
- Evaluation with RMSE and MAE; prediction vs. ground truth plots

| Concept | Implementation detail |
|---|---|
| Look-back window | 30 days |
| Architecture | LSTM(64, return_sequences=True) → Dropout(0.2) → LSTM(32) → Dense(1) |
| Train/Test split | 80/20 temporal split |

---

## Exercise 2 — CNN for Image Classification (CIFAR-10)

**Task:** Classify 32×32 colour images into 10 object categories.

**Dataset:** CIFAR-10 (60,000 images, 10 classes).

**Approach:**
- Pixel normalisation to [0, 1]
- Convolutional architecture with `Conv2D`, `MaxPooling2D`, `BatchNormalization` and `Dropout`
- Data augmentation (horizontal flip, random zoom) to improve generalisation
- Evaluation with accuracy and confusion matrix

---

## Repository Structure

```
deep-learning-keras/
├── Pablo_Prol_Prieto.ipynb    # Main notebook (LSTM + CNN)
└── README.md
```

---

## Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
