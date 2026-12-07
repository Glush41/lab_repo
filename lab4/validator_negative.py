import numpy as np
from validator import Validator

def make_foreign(X, seed=42):
    rng = np.random.default_rng(seed)
    X_shift = X + rng.normal(0, 1.0, X.shape)
    X_noise = rng.uniform(0, 1, X.shape)
    return X_shift, X_noise

if __name__ == "__main__":
    print("foreign examples: shift, noise")
