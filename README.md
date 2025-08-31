# 🖼 Meme Classification using CNN

This project implements a **Convolutional Neural Network (CNN)** in PyTorch to classify memes into **Vulgar** and **Non-Vulgar** categories.

---

## ✅ Features
- Custom `MemeDataset` class for image loading and preprocessing.
- CNN architecture with convolution, pooling, and fully connected layers.
- Binary classification using `BCEWithLogitsLoss` with `pos_weight` for imbalance handling.
- Evaluation using `classification_report` (Precision, Recall, F1-score).

---

## 📂 Project Structure

 ├── memes.csv # Dataset file (image names and labels)
├── memes/ # Folder containing meme images
├── CNN.py # Main training script
├── README.md # Project documentation

Example Output
Epoch [1/20], Loss: 0.9113
...
Epoch [20/20], Loss: 0.0567

Test Classification Report:
               precision    recall  f1-score   support

         0.0       0.64      0.86      0.73
         1.0       0.52      0.24      0.33
