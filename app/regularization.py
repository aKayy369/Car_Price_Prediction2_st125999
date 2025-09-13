import numpy as np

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
