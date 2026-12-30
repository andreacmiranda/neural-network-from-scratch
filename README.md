# Neural Network from Scratch

A tiny neural network in pure NumPy — no PyTorch, no TensorFlow, no
scikit-learn. Every matrix multiply is visible, so every line is
explainable in an interview.

**Task:** classify points from three interleaved spirals (300 points,
2 features, 3 classes). A linear model can't separate spirals; one
hidden layer with ReLU can.

**Architecture:** 2 inputs → 16 hidden units (ReLU) → 3 outputs (softmax),
trained with cross-entropy loss.

![Training curves and learned decision boundary](visual-training.png)

![How one point travels through the network](visual-architecture.png)

## Run it

```bash
pip install numpy
python nn.py
```

## Status

- [x] **Session 1 — forward pass.** Data generation, parameter init,
      ReLU hidden layer, softmax output, cross-entropy loss, accuracy.
      Untrained loss sits near 1.099 (= −log(1/3), random guessing),
      which is exactly what an untrained net should report.
- [x] **Session 2 — backpropagation + gradient descent.** Gradients
      for W1, b1, W2, b2 derived by hand; 10,000 training steps.
      Loss fell 1.094 → 0.116 and training accuracy rose 33% → 98.7%.
      Debugging note: the first attempt stalled near 48% because the
      weights were initialized too small (0.01) and the spirals were
      wound too tightly; fixing initialization scale fixed learning.
- [ ] **Session 3 — held-out test set + decision boundary.** The
      98.7% above is training accuracy; next, evaluate on unseen
      points to measure generalization honestly.
- [ ] **Polish.** Final accuracy, what I'd improve (more hidden units,
      regularization, mini-batches), 60-second interview explanation.

## Concepts this demonstrates

- Why weights start small and random (symmetry breaking)
- ReLU and why non-linearity is the whole point of a hidden layer
- Softmax with the max-subtraction trick for numerical stability
- Cross-entropy loss and what its value means at initialization
- (Next) Chain rule / backpropagation, gradient descent, learning rate

## Resume bullet (draft, finish after session 2)

> Built a neural network from scratch in NumPy (forward pass,
> backpropagation, gradient descent) that classifies a 3-class spiral
> dataset, reaching 98.7% training accuracy; visualized the learned
> decision boundary and loss curve. (Held-out evaluation next.)
