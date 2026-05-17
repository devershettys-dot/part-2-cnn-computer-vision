# Part 2 — Computer Vision: Manufacturing Defect CNN Classifier

## Overview
A CNN-based image classifier that detects surface defects on manufactured products.
The model classifies product images into four categories: **normal, scratch, dent, stain**.

---

## Task 1: Problem Identification — Image Classification

This dataset represents an **Image Classification** problem.

Each image belongs to exactly one of four categories, and the model's task is to
assign the correct category label to each input image. There is no need to localise
or segment objects within the image — only a single class label per image is required.
This makes it a multi-class image classification task, as opposed to object detection
(which requires bounding boxes) or semantic/instance segmentation (which requires
pixel-level labels).

---

## Task 2: Dataset Summary

| Property | Value |
|---|---|
| Total images | 480 |
| Classes | 4 (normal, scratch, dent, stain) |
| Images per class | 120 each |
| Image dimensions | 64 × 64 × 3 (RGB) |
| Class imbalance | None — perfectly balanced |
| Missing data | None |

---

## Task 3: Preprocessing

- **Resize**: all images resized to 64×64 pixels
- **Normalise**: pixel values scaled from [0,255] to [0,1] by dividing by 255
- **Encode labels**: string labels encoded to integers using `LabelEncoder`
- **Train/test split**: 80/20 stratified split (384 train, 96 test)
- **Augmentation** (on training data): random rotation (±15°), horizontal flip,
  width/height shift (±10%), zoom (±10%) via `ImageDataGenerator`

---

## Task 4: CNN Architecture

```
Input: (64, 64, 3)
  └─ Conv2D(32, 3×3, ReLU) + MaxPooling2D(2×2)   → (32, 32, 32)
  └─ Conv2D(64, 3×3, ReLU) + MaxPooling2D(2×2)   → (16, 16, 64)
  └─ Conv2D(128, 3×3, ReLU) + MaxPooling2D(2×2)  → (8, 8, 128)
  └─ Flatten                                       → (8192,)
  └─ Dense(128, ReLU) + Dropout(0.4)
  └─ Dense(4, Softmax)                             → class probabilities
```

- **Loss**: categorical cross-entropy (sparse)
- **Optimizer**: Adam (lr = 0.001)
- **Regularisation**: Dropout (0.4), EarlyStopping (patience=10)

---

## Task 5: Results

| Metric | Value |
|---|---|
| Test Accuracy | **91.67%** |
| Dent F1 | 0.86 |
| Normal F1 | 0.98 |
| Scratch F1 | 0.86 |
| Stain F1 | 0.96 |
| Epochs trained | 39 (early stopping) |

The model performs best on `normal` and `stain`, and slightly lower on `dent` and
`scratch` — classes that can look similar in texture patterns.

---

## Task 6: CNN Concept Explanations

### What is Convolution?
Convolution is the core operation in a CNN. A small learnable filter (e.g. 3×3 pixels)
slides across the input image and at each position computes a dot product with that
patch of pixels. This produces a feature map that highlights regions where the pattern
matching the filter is found. Early layers learn simple patterns like edges and corners;
deeper layers combine these into higher-level features like textures and shapes — exactly
what distinguishes a "dent" from a "scratch".

### Why is Pooling Used?
Pooling (e.g. MaxPooling 2×2) downsamples the feature maps by taking the maximum value
in each 2×2 region. This serves two purposes: it reduces the spatial size of the
representation (making computation cheaper and reducing overfitting), and it introduces
a degree of translation invariance — the model recognises a scratch whether it appears
slightly left or right in the image.

### Why is ReLU Commonly Used in CNNs?
ReLU (Rectified Linear Unit) outputs `max(0, x)`. It is preferred because:
- It is computationally fast (a simple threshold)
- It avoids the vanishing gradient problem that affects sigmoid and tanh in deep networks
- It introduces sparsity — neurons that are not activated produce zero, making the
  network more efficient and less likely to overfit

### Why are CNNs Better than Regular Feed-Forward Networks for Images?
A regular dense network treats each pixel independently and has no concept of spatial
relationships. For a 64×64 RGB image, a single dense layer would require 64×64×3 =
12,288 weights per neuron — and neighbouring pixels would be treated as unrelated.
CNNs use shared weights (the same filter applied everywhere), so they naturally learn
that a texture pattern means the same thing regardless of where it appears in the image.
This makes them far more parameter-efficient and better at capturing the spatial
structure that makes visual patterns recognisable.

---

## Task 7: Business Use Case — Manufacturing Quality Inspection

**Domain: Manufacturing**

In a production line for consumer electronics or automotive components, every part must
be inspected for surface defects before shipping. Traditional human visual inspection is
slow, inconsistent, and expensive — a single inspector can only check a limited number
of parts per hour and is prone to fatigue.

A CNN-based defect classifier like this one can be deployed on a camera-equipped
conveyor belt to inspect each part in real time:

- **Normal** parts pass directly to packaging
- **Scratch** or **Dent** parts are flagged for rework or discarded
- **Stain** parts may indicate a contamination issue in an upstream process

Beyond reducing manual labour, this system captures structured data on defect rates
over time, enabling predictive maintenance — if dent detections spike, it may signal
a worn stamping tool that needs replacement before it causes a larger production failure.

Companies like Foxconn, Bosch, and BMW already deploy similar computer vision systems
on high-volume production lines, achieving inspection throughput of thousands of parts
per hour at accuracy levels that consistently exceed human performance.

---

## Repository Structure
```
part-2-computer-vision/
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── sample_images.png
    ├── training_curves.png
    ├── confusion_matrix.png
    ├── sample_predictions.png
    └── classification_report.csv
```

## Setup
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
