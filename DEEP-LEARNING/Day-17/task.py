
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Example class names for CIFAR-10
class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# Replace these example arrays with the actual labels
# collected from your trained CNN.
actual_labels = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
predicted_labels = np.array([0, 1, 2, 2, 4, 5, 6, 7, 8, 9])

# TODO 1: Calculate accuracy
accuracy = accuracy_score(actual_labels, predicted_labels)

# TODO 2: Calculate macro precision
macro_precision = precision_score(
    actual_labels, predicted_labels,
    average="macro", zero_division=0
)

# TODO 3: Calculate macro recall
macro_recall = recall_score(
    actual_labels, predicted_labels,
    average="macro", zero_division=0
)

# TODO 4: Calculate macro F1-score
macro_f1 = f1_score(
    actual_labels, predicted_labels,
    average="macro", zero_division=0
)

# TODO 5: Create confusion matrix
cm = confusion_matrix(actual_labels, predicted_labels)

# TODO 6: Calculate per-class accuracy
correct = np.diag(cm)
total = np.sum(cm, axis=1)

per_class_accuracy = np.divide(
    correct,
    total,
    out=np.zeros_like(correct, dtype=float),
    where=total != 0
)

# TODO 7: Identify class with lowest accuracy
lowest_class_index = np.argmin(per_class_accuracy)
lowest_class = class_names[lowest_class_index]
lowest_accuracy = per_class_accuracy[lowest_class_index] * 100

# TODO 8: Print all evaluation results
print("CNN MODEL EVALUATION")
print("--------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro Precision:", round(macro_precision, 4))
print("Macro Recall:", round(macro_recall, 4))
print("Macro F1-score:", round(macro_f1, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nPer-Class Accuracy:")
for i, name in enumerate(class_names):
    print(name, ":", round(per_class_accuracy[i] * 100, 2), "%")

print("\nLowest Accuracy Class:")
print(lowest_class, ":", round(lowest_accuracy, 2), "%")
