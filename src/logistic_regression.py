import numpy as np

class LogisticRegressionCustom:
    def __init__(self, lr=0.1, n_epochs=200):
        self.lr = lr
        self.n_epochs = n_epochs
        self.w = None
        self.b = None

    def sigmoid(self, z):
        z = np.clip(z, -20, 20)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        y = np.asarray(y).astype(float)
        N, d = X.shape
        self.w = np.zeros(d, dtype=float)
        self.b = 0.0

        for epoch in range(self.n_epochs):
            
            z = X @ self.w + self.b
            y_hat = self.sigmoid(z)

            loss = -np.mean(y * np.log(y_hat + 1e-8) + (1 - y) * np.log(1 - y_hat + 1e-8))

           
            grad_w = np.asarray(X.T @ (y_hat - y)).ravel() / N
            grad_b = float(np.mean(y_hat - y))

            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b

            if epoch % 50 == 0:
                print(f"Epoch {epoch}, Loss={loss:.4f}")

        return self

    def predict_proba(self, X):
        z = X @ self.w + self.b
        return self.sigmoid(z)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
