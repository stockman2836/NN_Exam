# MNIST Neural Network Classifier

PyTorch implementation of a feedforward neural network for MNIST digit classification.

## Architecture

3-layer fully connected network:
- Input: 784 (28x28 grayscale images)
- Hidden 1: 128 neurons (ReLU)
- Hidden 2: 64 neurons (ReLU)
- Output: 10 classes (digits 0-9)

Total parameters: 109,321

## Dataset

MNIST handwritten digits dataset in PNG format.
- Training: 70%
- Validation: 15%
- Test: 15%

## Training

- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss
- Batch size: 32
- Epochs: 5
- Device: CUDA if available, otherwise CPU

## Files

- `main.py`: Main training script
- `NNpythorch.ipynb`: Jupyter notebook with same implementation
- `mnist_png/`: Dataset directory

## Requirements

- torch
- torchvision
- torchinfo
- matplotlib
- scikit-learn

## Usage

```bash
python main.py
```

## Metrics

Model outputs:
- Training/validation loss and accuracy plots
- Confusion matrix
- F1 score, recall, precision, accuracy
