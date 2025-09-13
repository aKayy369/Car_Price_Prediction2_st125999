import numpy as np

class LinearRegression:
    def __init__(self, regularization, lr=0.001, method='batch',
                 num_epochs=500, batch_size=50,
                 momentum=0.9, use_momentum=True, init_method='xavier',
                 grad_clip=1e3):
        self.lr = lr
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.method = method
        self.regularization = regularization
        self.momentum = momentum
        self.use_momentum = use_momentum
        self.init_method = init_method
        self.grad_clip = grad_clip
        self.theta = None

    def _init_theta(self, n):
        """Initialize weights."""
        if self.init_method == 'xavier':
            lower, upper = -(1.0 / np.sqrt(n)), (1.0 / np.sqrt(n))
            return lower + np.random.rand(n) * (upper - lower)
        elif self.init_method == 'zeros':
            return np.zeros(n)
        else:
            raise ValueError("init_method must be 'xavier' or 'zeros'")

    def fit(self, X, y):
        """Train the model."""
        m, n = X.shape
        self.theta = self._init_theta(n)
        prev_step = np.zeros_like(self.theta)

        for epoch in range(self.num_epochs):
            if self.method == "sto":
                for i in range(m):
                    Xi = X[i].reshape(1, -1)
                    yi = y[i:i+1]
                    prev_step = self._train(Xi, yi, prev_step)
            elif self.method == "mini":
                for start in range(0, m, self.batch_size):
                    Xi = X[start:start+self.batch_size]
                    yi = y[start:start+self.batch_size]
                    prev_step = self._train(Xi, yi, prev_step)
            else:  # batch
                prev_step = self._train(X, y, prev_step)

    def _train(self, X, y, prev_step):
        """Perform one training step."""
        yhat = self.predict(X).reshape(-1)
        y = y.reshape(-1)
        m = X.shape[0]

        grad = (1.0/m) * (X.T @ (yhat - y))

        reg_grad = self.regularization.derivation(self.theta)
        reg_grad = np.array(reg_grad, dtype=float)
        reg_grad[0] = 0.0  # don’t regularize bias

        grad = grad + reg_grad
        prev_step = self.update(grad, prev_step)
        return prev_step

    def update(self, grad, prev_step):
        """Update weights using gradient descent."""
        grad = np.clip(grad, -self.grad_clip, self.grad_clip)
        step = self.lr * grad

        if self.use_momentum:
            self.theta = self.theta - step + self.momentum * prev_step
        else:
            self.theta = self.theta - step

        return step

    def predict(self, X):
        """Predict output for given input."""
        return (X @ self.theta).ravel()
