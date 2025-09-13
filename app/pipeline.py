import numpy as np

class CarPricePipeline:
    def __init__(self, preprocessor, xscaler, yscaler, model):
        """
        Wrapper pipeline for preprocessing, scaling, and prediction.
        """
        self.preprocessor = preprocessor
        self.xscaler = xscaler
        self.yscaler = yscaler
        self.model = model

    def predict(self, X_raw):
        """
        Predict car prices from raw input DataFrame.
        """
        # Apply preprocessing
        X_pre = self.preprocessor.transform(X_raw)

        # Convert sparse to dense if necessary
        if hasattr(X_pre, "toarray"):
            X_pre = X_pre.toarray()

        # Scale features
        X_scaled = self.xscaler.transform(X_pre)
        if hasattr(X_scaled, "toarray"):
            X_scaled = X_scaled.toarray()

        # Add bias column (intercept)
        X_aug = np.hstack([np.ones((X_scaled.shape[0], 1)), X_scaled])

        # Predict log-scaled target
        y_log_scaled = self.model.predict(X_aug)

        # Inverse transform target
        y_log = self.yscaler.inverse_transform(y_log_scaled.reshape(-1, 1)).ravel()
        y_final = np.expm1(y_log)

        # Clamp to avoid unrealistic predictions
        y_final = np.maximum(50000, y_final)

        return y_final
class NormalReg:
    def __init__(self, alpha=0.0):
        self.alpha = alpha
    def derivation(self, theta):
        return np.zeros_like(theta)

class LassoReg:
    def __init__(self, alpha=0.01):
        self.alpha = alpha
    def derivation(self, theta):
        return self.alpha * np.sign(theta)

class RidgeReg:
    def __init__(self, alpha=0.01):
        self.alpha = alpha
    def derivation(self, theta):
        return self.alpha * theta

class PolynomialReg:
    def __init__(self, alpha=0.01, degree=2):
        self.alpha = alpha
        self.degree = degree
    def derivation(self, theta):
        return self.alpha * (theta ** self.degree)

# =====================================================
# Custom Linear Regression
# =====================================================
class LinearRegression(object):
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
        if self.init_method == 'xavier':
            lower, upper = -(1.0 / np.sqrt(n)), (1.0 / np.sqrt(n))
            return lower + np.random.rand(n) * (upper - lower)
        elif self.init_method == 'zeros':
            return np.zeros(n)
        else:
            raise ValueError("init_method must be 'xavier' or 'zeros'")

    def fit(self, X, y):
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
        grad = np.clip(grad, -self.grad_clip, self.grad_clip)
        step = self.lr * grad
        if self.use_momentum:
            self.theta = self.theta - step + self.momentum * prev_step
        else:
            self.theta = self.theta - step
        return step

    def predict(self, X):
        return (X @ self.theta).ravel()