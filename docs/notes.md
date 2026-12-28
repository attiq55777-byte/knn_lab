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

## Part 10: Why report K=7 and not K=3?
K=3 scores highest on the test set, but choosing K that way uses the test set for tuning,
so its score would no longer be a fair estimate for unseen data.
K=7 was chosen by 5-fold cross-validation on the training data only, so it is the one to report.

## Part 11: Effect of scaling
Without scaling, test accuracy drops to about 0.930, 0.912 and 0.930 for K=3, 5 and 7.
This fits my Part 4 prediction: large-valued features such as area dominate the distance.

## Conclusion
My KNN class gave the same predictions as scikit-learn for every K tested.
Cross-validation selected K=7, which reached about 0.974 test accuracy.
Scaling improved accuracy, because without it large-valued features dominate the distance.
Very large K values can oversimplify, so K should be chosen with cross-validation.
