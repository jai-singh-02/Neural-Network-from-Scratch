# Neural Network From Scratch (NumPy)

A simple Artificial Neural Network (2 inputs → 3 hidden neurons → 1 output) built from scratch using only NumPy — no TensorFlow or PyTorch. This project implements forward propagation, backpropagation, and gradient descent manually.

## What It Does

Trains a neural network on a binary classification dataset and predicts 0/1 outcomes.

## Architecture

```
Input (2) → Hidden Layer (3 neurons, Sigmoid) → Output (1 neuron, Sigmoid)
```

## Concepts Used

- Forward Propagation
- Sigmoid Activation
- Binary Cross-Entropy (Log Loss)
- Backpropagation (Chain Rule)
- Gradient Descent

## How to Run

```bash
pip install numpy scikit-learn
python Numpy-Neural-Network.py
```

## Result

- Training Accuracy: ~92%
- Test Accuracy: ~94%

## Tech Stack

Python, NumPy, scikit-learn (for dataset + train/test split only)