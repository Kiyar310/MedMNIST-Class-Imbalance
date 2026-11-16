Medical Image Classification - Imbalanced Datasets

## Overview

BreastMNIST is a binary classification task (malignant vs. benign breast ultrasound images) with a significant class imbalance in the training split.

This project implements and compares four strategies:


> **Baseline**: Standard cross-entropy loss, no imbalance compensation

> **Weighted loss**: Class-weighted loss function that penalizes minority-class errors more strongly

> **Oversampling**: Duplicates minority-class samples in the training set until both classes are balanced

> **Undersampling**: Reduces majority-class samples in the training set until both classes are balanced

Metrics reported: accuracy, precision, recall, F1-score, confusion matrix, false-positive rate, and false-negative rate.

---

## Installation

**Requirements:** Julia 1.9+ and the BreastMNIST dataset file.

```bash
git clone https://github.com/Kiyar310/MedMNIST-Class-Imbalance.git
cd med-mnist-class-imbalance-jl
julia --project=@. -e "import Pkg; Pkg.instantiate()"
```

Download `breastmnist_64.npz` from [MedMNIST](https://medmnist.com/) and place it at `data/breastmnist_64.npz`. Data is a local directory you create in your own IDE.

---


## Dataset
BreastMNIST: Part of the [MedMNIST v2](https://medmnist.com/) benchmark. Images are 64×64 greyscale breast ultrasound scans labelled as malignant (`0`) or benign (`1`)

---

## Usage
---
```bash
# Baseline training
julia --project=@. script/run_baseline.jl

# Weighted-loss training
julia --project=@. script/run_weighted.jl

# Run the test suite
julia --project=@. -e "import Pkg; Pkg.test()"

# Quick dataset sanity check
julia --project=@. test/smoke_test.jl

# Oversampling training
julia --project=@. script/run_oversampling.jl

# Undersampling training
julia --project=@. script/run_undersampling.jl

# Compare all methods
julia --project=@. script/run_comparison.jl
```
---

## Model

> ### Baseline CNN 
> As a baseline, we implemented a convolutional neural network using Flux.jl. The model receives normalized 64x64 grayscale images and outputs two logits, one for each class. It is trained with standard cross-entropy loss without any special imbalance handling. This gives us a reference point for comparing later mitigation methods.



> ### Weighted Loss 
> For the first imbalance mitigation approach, we used a weighted loss function. The training data itself stays unchanged, but mistakes on the minority class are penalized more strongly. This encourages the model to pay more attention to malignant samples instead of mainly optimizing for the majority class.

> ### Oversampling 
> For oversampling, we duplicated samples from the minority class in the training set until both classes had the same number of training examples. Validation and test data were not changed. This allows the model to see malignant examples more often during training without removing any benign samples.


> ### Undersampling
> For undersampling, we randomly reduced the number of majority-class samples in the training set until both classes had the same size. Again, validation and test data were kept unchanged. This creates a balanced training set, but it also removes some benign examples, which can reduce the amount of information available during training.

> ### Comparison
> We compare the baseline CNN, weighted loss, oversampling, and undersampling using the same evaluation metrics. The goal is not only to maximize accuracy, but also to understand the trade-off between detecting malignant cases and avoiding false alarms. In this context, recall and false negative rate are especially important, because false negatives mean malignant cases that the model failed to detect.



---


## Results

Oversampling usually gives a strong overall balance because it keeps all original training samples and increases the representation of the minority class. Undersampling can improve recall because the model is forced to pay more attention to malignant cases, but it may also increase the false positive rate because many benign samples are removed from training. Weighted loss is a model-level approach that changes the optimization objective without changing the dataset.

Overall, these experiments show why class imbalance should not be evaluated with accuracy alone. Metrics such as recall, F1-score, false negative rate, and the confusion matrix provide a more realistic view of how the model behaves on medically relevant minority-class examples.

The script `script/run_comparison.jl` trains and evaluates all implemented approaches on the same dataset split. It prints a comparison table containing accuracy, precision, recall, F1-score, false-positive rate, and false-negative rate, followed by the confusion matrix for each method.

This makes it easier to compare the different imbalance mitigation strategies directly. In our setting, recall and false-negative rate are especially important because the minority class represents malignant cases. A false negative means that a malignant case was predicted as benign, which is particularly problematic in a medical classification task.

Example output from `script/run_comparison.jl`:

| Method | Accuracy | Precision | Recall | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.8397 | 0.7742 | 0.5714 | 0.6575 | 0.0614 | 0.4286 |
| Weighted Loss | 0.7949 | 0.6562 | 0.5000 | 0.5676 | 0.0965 | 0.5000 |
| Oversampling | 0.8333 | 0.7353 | 0.5952 | 0.6579 | 0.0789 | 0.4048 |
| Undersampling | 0.6538 | 0.4250 | 0.8095 | 0.5574 | 0.4035 | 0.1905 |

In this run, the baseline and oversampling approaches achieved the strongest overall performance in terms of accuracy and F1-score. Undersampling achieved the highest recall and the lowest false-negative rate, meaning it detected more malignant cases, but it also produced many more false positives. This shows the typical trade-off in imbalanced medical classification: improving sensitivity to malignant cases can reduce overall accuracy and precision.
