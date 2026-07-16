Medical Image Classification - Imbalanced Datasets

## Overview

BreastMNIST is a binary classification task (malignant vs. benign breast ultrasound images) with a significant class imbalance in the training split.

This project implements and compares two strategies:


> **Baseline** : Standard cross-entropy loss, no compensation

> **Weighted loss**  Inverse-frequency class weights penalise minority-class errors more heavily 

Metrics reported: accuracy, precision, recall, F1-score, confusion matrix, false-positive rate, and false-negative rate.

---

## Installation

**Requirements:** Julia 1.9+ and the BreastMNIST dataset file.

```bash
git clone <repo-url>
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

