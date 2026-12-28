import numpy as np

class KNNScratch:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X = np.asarray(X)
        self.y = np.asarray(y)
        return self

    def predict(self, X):
        predictions = []
        for x in np.asarray(X):
            distances = np.sqrt(((self.X - x) ** 2).sum(axis=1))
            nearest = np.argsort(distances, kind="stable")[:self.k]
            votes = np.bincount(self.y[nearest])
            predictions.append(votes.argmax())  # tie: smaller label
        return np.array(predictions)
