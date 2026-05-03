"""
model/model.py
Définition du modèle ML utilisé par les clients et le serveur.
"""
import numpy as np


class MLP:
    """
    Perceptron Multi-Couches léger (sans framework lourd).
    Architecture : Input(784) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)
    Compatible MNIST (28x28 images, 10 classes).
    """

    def __init__(self):
        np.random.seed(42)
        self.layers = [784, 128, 64, 10]
        self.weights = self._init_weights()

    def _init_weights(self):
        weights = {}
        for i in range(len(self.layers) - 1):
            scale = np.sqrt(2.0 / self.layers[i])
            weights[f"W{i}"] = np.random.randn(self.layers[i], self.layers[i + 1]) * scale
            weights[f"b{i}"] = np.zeros((1, self.layers[i + 1]))
        return weights

    # ── Activations ──────────────────────────────────────────────────────────
    def _relu(self, x):
        return np.maximum(0, x)

    def _relu_deriv(self, x):
        return (x > 0).astype(float)

    def _softmax(self, x):
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    # ── Forward / Backward ───────────────────────────────────────────────────
    def forward(self, X):
        self._cache = {"A0": X}
        A = X
        for i in range(len(self.layers) - 2):
            Z = A @ self.weights[f"W{i}"] + self.weights[f"b{i}"]
            A = self._relu(Z)
            self._cache[f"Z{i}"] = Z
            self._cache[f"A{i+1}"] = A
        Z_last = A @ self.weights[f"W{len(self.layers)-2}"] + self.weights[f"b{len(self.layers)-2}"]
        A_out = self._softmax(Z_last)
        self._cache[f"Z{len(self.layers)-2}"] = Z_last
        self._cache[f"A{len(self.layers)-1}"] = A_out
        return A_out

    def backward(self, X, y_onehot, lr=0.01):
        m = X.shape[0]
        n_layers = len(self.layers) - 1
        grads = {}

        # Softmax + cross-entropy gradient
        dA = self._cache[f"A{n_layers}"] - y_onehot

        for i in reversed(range(n_layers)):
            A_prev = self._cache[f"A{i}"]
            dW = A_prev.T @ dA / m
            db = np.sum(dA, axis=0, keepdims=True) / m
            grads[f"W{i}"] = dW
            grads[f"b{i}"] = db
            if i > 0:
                dA = dA @ self.weights[f"W{i}"].T * self._relu_deriv(self._cache[f"Z{i-1}"])
            self.weights[f"W{i}"] -= lr * dW
            self.weights[f"b{i}"] -= lr * db

        return grads

    # ── Helpers ──────────────────────────────────────────────────────────────
    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def evaluate(self, X, y):
        preds = self.predict(X)
        acc = np.mean(preds == y)
        probs = self.forward(X)
        y_oh = np.eye(10)[y]
        loss = -np.mean(np.sum(y_oh * np.log(probs + 1e-9), axis=1))
        return acc, loss

    def get_weights(self):
        return {k: v.copy() for k, v in self.weights.items()}

    def set_weights(self, new_weights):
        self.weights = {k: v.copy() for k, v in new_weights.items()}
