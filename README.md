# Edge-Optimized Crop Health Classifier

An end-to-end computer vision and deep learning pipeline engineered to diagnose crop pathologies from digital leaf imagery. This repository implements a fine-tuned Deep Convolutional Neural Network (CNN) utilizing the MobileNetV3 Large backbone, optimized with custom linear heads to achieve low-latency inference on resource-constrained Edge AI nodes and IoT gateways.

---

## 🏗️ System Architecture & Data Pipeline

The pipeline abstracts raw image ingestion into a deterministic, normalized tensor stream optimized for matrix operations on CUDA-accelerated hardware.

[Raw Leaf Image]
│
▼ (Transforms & Augmentations)
[Resize: 224x224] ──> [Random Rotation & Flips] ──> [ImageNet Standard Normalization]
│
▼
[MobileNetV3 Feature Extractor]
(Frozen Pre-trained Backbones)
│
▼
[Custom Linear Classifier Head]
│
▼
[Logits ──> Softmax Function]
│
▼
[Class & Confidence Score]

### 1. Augmentation & Tensor Normalization
To prevent overfitting on environmental noise (varying lighting, camera angles, shadows) and improve cross-dataset generalization, the input stream undergoes strict mathematical preprocessing. Input channels are dynamically resized to 224x224x3 and passed through a stochastic pipeline of random horizontal flips and rotations bounded at 15 degrees. Arrays are cast to tensors and normalized using ImageNet standard channels to align our target input domain distribution with the pre-trained feature extractor spaces using the standard mean and standard deviation matrices.

### 2. Transfer Learning Strategy
Rather than optimizing thousands of deep spatial feature layers from scratch—which introduces extreme computational overhead and vanishing gradient vulnerabilities—the system employs targeted Feature Extraction (Transfer Learning). The deep convolutional layers of the MobileNetV3 Large architecture are explicitly frozen, locking in generic structural feature detectors (edges, textures, gradients) learned over millions of historical training samples. The terminal pooling layer routes directly into a completely rewritten, randomly initialized dense linear layer. Optimization gradients are funneled strictly into this newly created head to map abstract spatial vectors cleanly down into our distinct target agricultural classes.

---

## 📊 Evaluation & Convergence Profiles

The network was trained using the Adam optimization algorithm to minimize categorical Cross-Entropy loss over an 80/20 train-validation partition of localized agricultural subsets.

### Training Log Analysis

Using device: cuda
Epoch 1/5 ── Train Loss: 0.2955 Acc: 0.9262 | Val Loss: 0.4620 Acc: 0.7339
Epoch 2/5 ── Train Loss: 0.1140 Acc: 0.9768 | Val Loss: 0.2390 Acc: 0.8790
Epoch 3/5 ── Train Loss: 0.0868 Acc: 0.9818 | Val Loss: 0.1147 Acc: 0.9617
Epoch 4/5 ── Train Loss: 0.0713 Acc: 0.9813 | Val Loss: 0.0742 Acc: 0.9798
Epoch 5/5 ── Train Loss: 0.0600 Acc: 0.9843 | Val Loss: 0.0563 Acc: 0.9879
Model saved successfully as crop_mobilenetv3.pth

That is likely due to the bullet points trying to break up the text. Let’s clean that up entirely.

Here is the exact, unformatted Markdown string for your `README.md`. You can copy the entire block below and paste it directly into your file without any text fracturing.

```markdown
# Edge-Optimized Crop Health Classifier

An end-to-end computer vision and deep learning pipeline engineered to diagnose crop pathologies from digital leaf imagery. This repository implements a fine-tuned Deep Convolutional Neural Network (CNN) utilizing the MobileNetV3 Large backbone, optimized with custom linear heads to achieve low-latency inference on resource-constrained Edge AI nodes and IoT gateways.

---

## 🏗️ System Architecture & Data Pipeline

The pipeline abstracts raw image ingestion into a deterministic, normalized tensor stream optimized for matrix operations on CUDA-accelerated hardware.


```

[Raw Leaf Image]
│
▼ (Transforms & Augmentations)
[Resize: 224x224] ──> [Random Rotation & Flips] ──> [ImageNet Standard Normalization]
│
▼
[MobileNetV3 Feature Extractor]
(Frozen Pre-trained Backbones)
│
▼
[Custom Linear Classifier Head]
│
▼
[Logits ──> Softmax Function]
│
▼
[Class & Confidence Score]


### 1. Augmentation & Tensor Normalization
To prevent overfitting on environmental noise (varying lighting, camera angles, shadows) and improve cross-dataset generalization, the input stream undergoes strict mathematical preprocessing. Input channels are dynamically resized to 224x224x3 and passed through a stochastic pipeline of random horizontal flips and rotations bounded at 15 degrees. Arrays are cast to tensors and normalized using ImageNet standard channels to align our target input domain distribution with the pre-trained feature extractor spaces using the standard mean and standard deviation matrices.

### 2. Transfer Learning Strategy
Rather than optimizing thousands of deep spatial feature layers from scratch—which introduces extreme computational overhead and vanishing gradient vulnerabilities—the system employs targeted Feature Extraction (Transfer Learning). The deep convolutional layers of the MobileNetV3 Large architecture are explicitly frozen, locking in generic structural feature detectors (edges, textures, gradients) learned over millions of historical training samples. The terminal pooling layer routes directly into a completely rewritten, randomly initialized dense linear layer. Optimization gradients are funneled strictly into this newly created head to map abstract spatial vectors cleanly down into our distinct target agricultural classes.

---

## 📊 Evaluation & Convergence Profiles

The network was trained using the Adam optimization algorithm to minimize categorical Cross-Entropy loss over an 80/20 train-validation partition of localized agricultural subsets.

### Training Log Analysis

Using device: cuda
Epoch 1/5 ── Train Loss: 0.2955 Acc: 0.9262 | Val Loss: 0.4620 Acc: 0.7339
Epoch 2/5 ── Train Loss: 0.1140 Acc: 0.9768 | Val Loss: 0.2390 Acc: 0.8790
Epoch 3/5 ── Train Loss: 0.0868 Acc: 0.9818 | Val Loss: 0.1147 Acc: 0.9617
Epoch 4/5 ── Train Loss: 0.0713 Acc: 0.9813 | Val Loss: 0.0742 Acc: 0.9798
Epoch 5/5 ── Train Loss: 0.0600 Acc: 0.9843 | Val Loss: 0.0563 Acc: 0.9879
Model saved successfully as crop_mobilenetv3.pth

### Core Performance Metrics
The system achieved a final validation accuracy of 98.79%. Categorical validation loss converged smoothly from an initial 0.4620 down to 0.0563, demonstrating stable descent profiles without manifesting overfitting artifacts or divergence boundaries. By leveraging inverted residual blocks and linear bottlenecks inherent to MobileNetV3, the model achieves minimal parameter density, locking in ultra-fast forward-pass times making it highly viable for local embedded hardware architectures.

---

## 📂 Repository Layout

```text
├── .gitignore              # Strict filters preventing dataset and binary weight leakage
├── requirements.txt        # Exact runtime environment dependencies
├── train.py                # Core data transformation, neural architecture, and training pipeline
├── inference.py            # Low-overhead standalone evaluation engine for new imagery
└── README.md               # System architectural documentation
```

## How to Run
Install dependencies:
```bash
pip install -r requirements.txt
```
Train the model:
```bash
python train.py
```

