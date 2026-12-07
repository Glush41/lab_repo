import numpy as np
from sklearn.decomposition import PCA

class Validator:
    def __init__(self, pca_components=50, distance_threshold=3.0, confidence_threshold=0.5):
        self.pca_components = pca_components
        self.distance_threshold = distance_threshold
        self.confidence_threshold = confidence_threshold
        self.pca = None
        self.mean = None
        self.cov_inv = None

    def fit(self, X, y):
        self.pca = PCA(n_components=self.pca_components, random_state=42)
        X_pca = self.pca.fit_transform(X)
        self.mean = X_pca.mean(axis=0)
        cov = np.cov(X_pca, rowvar=False)
        self.cov_inv = np.linalg.pinv(cov)
        self.class_means = {}
        for cls in np.unique(y):
            self.class_means[int(cls)] = X_pca[y == cls].mean(axis=0)

    def mahalanobis(self, X):
        X_pca = self.pca.transform(X)
        diff = X_pca - self.mean
        return np.sqrt(np.einsum("ij,jk,ik->i", diff, self.cov_inv, diff))

    def predict_reject(self, X, y_pred_proba=None):
        dist = self.mahalanobis(X)
        reject = dist > self.distance_threshold
        if y_pred_proba is not None:
            conf = y_pred_proba.max(axis=1)
            reject = reject | (conf < self.confidence_threshold)
        return reject, dist

    def save(self, path):
        np.savez(path, mean=self.mean, cov_inv=self.cov_inv,
                 pca_components=self.pca.components_,
                 pca_mean=self.pca.mean_,
                 distance_threshold=self.distance_threshold,
                 confidence_threshold=self.confidence_threshold)
