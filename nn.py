"""A tiny neural network built from scratch with NumPy.

Session 1: data, parameters, forward pass, loss, accuracy.
Session 2: backpropagation + gradient descent. The network now
learns: each training step measures the error, works out which
knobs (weights) caused it, and nudges every knob a little in the
direction that makes the error smaller. Repeat 10,000 times.

Architecture: 2 inputs -> 16 hidden (ReLU) -> 3 outputs (softmax)
Dataset: three interleaved spirals, 100 points each. A linear model
can't separate spirals; a hidden layer can. That's the point.
"""

import numpy as np


def make_spiral_data(points_per_class=100, classes=3, seed=0):
    """Three spiral arms. X: (300, 2), y: (300,) with labels 0, 1, 2."""
    rng = np.random.default_rng(seed)
    X = np.zeros((points_per_class * classes, 2))
    y = np.zeros(points_per_class * classes, dtype=int)
    for c in range(classes):
        ix = range(points_per_class * c, points_per_class * (c + 1))
        r = np.linspace(0.0, 1, points_per_class)
        t = np.linspace(c * 4, (c + 1) * 4, points_per_class) + rng.normal(0, 0.2, points_per_class)
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = c
    return X, y


class NeuralNet:
    def __init__(self, input_dim=2, hidden_dim=16, output_dim=3, seed=0):
        rng = np.random.default_rng(seed)
        # Random weights break symmetry: if every hidden unit started
        # identical, they'd all learn the same thing forever. Size
        # matters too: our first try used 0.01 everywhere and learned
        # painfully slowly (tiny weights -> tiny signals -> tiny
        # gradients). These scales keep signals a healthy size as
        # they pass through the layers.
        self.W1 = 0.5 * rng.standard_normal((input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = 0.35 * rng.standard_normal((hidden_dim, output_dim))
        self.b2 = np.zeros((1, output_dim))

    def forward(self, X):
        """Run data through the network. Returns class probabilities.

        Shapes for 300 points: X (300,2) -> hidden (300,16) -> probs (300,3).
        Each row of probs sums to 1: the model's confidence per class.
        """
        hidden_pre = X @ self.W1 + self.b1
        hidden = np.maximum(0, hidden_pre)              # ReLU: negatives -> 0
        scores = hidden @ self.W2 + self.b2             # raw scores ("logits")
        # Softmax, subtracting the row max first so exp() can't overflow.
        exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        # Remember the in-between values: backprop needs them to work
        # out how much each weight contributed to the final error.
        self._cache = (X, hidden_pre, hidden, probs)
        return probs

    def backward(self, y, reg=1e-3):
        """Backpropagation: figure out how to change every knob.

        Read this as blame assignment, working backwards:
        1. How wrong was each guess? (probs minus the correct answer)
        2. Which hidden units fed into those wrong scores? (via W2)
        3. Which inputs fed into those hidden units? (via W1)
        The result is a gradient for each weight: "turning this knob
        up would change the loss by this much." Gradient descent
        then turns every knob the opposite way.
        """
        X, hidden_pre, hidden, probs = self._cache
        n = len(y)

        # 1. Error at the output. For softmax + cross-entropy this
        #    simplifies beautifully to (predicted - correct).
        dscores = probs.copy()
        dscores[np.arange(n), y] -= 1
        dscores /= n

        # 2. Gradients for the second layer (hidden -> scores).
        #    reg adds a small penalty on big weights, which keeps
        #    the decision boundary smoother (regularization).
        dW2 = hidden.T @ dscores + reg * self.W2
        db2 = dscores.sum(axis=0, keepdims=True)

        # 3. Push the blame back into the hidden layer, then through
        #    ReLU: units that were switched off (pre-activation <= 0)
        #    get no blame, because they contributed nothing.
        dhidden = dscores @ self.W2.T
        dhidden[hidden_pre <= 0] = 0

        # 4. Gradients for the first layer (inputs -> hidden).
        dW1 = X.T @ dhidden + reg * self.W1
        db1 = dhidden.sum(axis=0, keepdims=True)
        return dW1, db1, dW2, db2

    def train(self, X, y, epochs=10000, learning_rate=1.0, reg=1e-3):
        """Gradient descent: guess, measure error, nudge, repeat.

        learning_rate is the step size. Too small = learns slowly.
        Too big = overshoots and the loss explodes. 1.0 works here
        because the data is small and well-scaled.
        Returns the loss history so we can plot it falling.
        """
        history = []
        for epoch in range(epochs):
            self.forward(X)                      # guess (fills cache)
            dW1, db1, dW2, db2 = self.backward(y, reg=reg)
            # Nudge every knob against its gradient.
            self.W1 -= learning_rate * dW1
            self.b1 -= learning_rate * db1
            self.W2 -= learning_rate * dW2
            self.b2 -= learning_rate * db2
            if epoch % 100 == 0 or epoch == epochs - 1:
                history.append((epoch, self.loss(X, y), self.accuracy(X, y)))
        return history

    def loss(self, X, y):
        """Cross-entropy: -log(probability assigned to the correct class).

        Confident and right -> near 0. Confident and wrong -> huge.
        Random guessing on 3 classes -> -log(1/3) = about 1.099.
        """
        probs = self.forward(X)
        correct_probs = probs[np.arange(len(y)), y]
        return -np.log(correct_probs + 1e-12).mean()

    def accuracy(self, X, y):
        return (self.forward(X).argmax(axis=1) == y).mean()


if __name__ == "__main__":
    X, y = make_spiral_data()
    net = NeuralNet()

    probs = net.forward(X)
    initial_loss, initial_acc = net.loss(X, y), net.accuracy(X, y)
    print(f"X shape:      {X.shape}")
    print(f"probs shape:  {probs.shape}")
    print(f"first row:    {probs[0].round(3)}  (sums to {probs[0].sum():.3f})")
    print(f"initial loss: {net.loss(X, y):.3f}  (random guessing = 1.099)")
    print(f"accuracy:     {net.accuracy(X, y):.1%}  (random guessing = 33.3%)")
    print()
    print("Training (backprop + gradient descent, 10,000 steps)...")
    history = net.train(X, y)
    for epoch, loss, acc in history[:-1:10]:
        print(f"  step {epoch:>5}: loss {loss:.3f}  accuracy {acc:.1%}")
    epoch, loss, acc = history[-1]
    print(f"  step {epoch:>5}: loss {loss:.3f}  accuracy {acc:.1%}")
    print()
    print(f"Final loss:     {net.loss(X, y):.3f}  (started at {initial_loss:.3f})")
    print(f"Final accuracy: {net.accuracy(X, y):.1%}  (started at {initial_acc:.1%})")
    print()
    print("Note: this accuracy is on the training data itself.")
    print("Session 3 holds out unseen points to test generalization.")
