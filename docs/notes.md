# Lab notes

## Part 4: Prediction
`mean area` goes up to about 2501, but `mean smoothness` only up to about 0.16.
Without scaling, I predict `mean area` will affect the distance far more.

## Part 6: How `predict` works
- `predictions = []`: an empty list to hold one answer per test sample.
- `for x in np.asarray(X)`: take the test samples one at a time.
- `distances = ...`: subtract `x` from every training sample, square, add across features and take the square root (Euclidean distance).
- `nearest = np.argsort(...)[:self.k]`: positions of the K smallest distances; "stable" keeps equal distances in their original order.
- `votes = np.bincount(self.y[nearest])`: count how many of those neighbours belong to each class.
- `predictions.append(votes.argmax())`: choose the class with most votes; a tie goes to the smaller label (0, malignant).
- `return np.array(predictions)`: return all answers as an array.

## Part 9: Why is training accuracy perfect at K=1?
Each training sample's nearest neighbour is itself (distance 0), so it gets its own label back.
This does not show that the model will do equally well on new data.
