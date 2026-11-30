
import torch
import torch.nn as nn

# Neural network
model = nn.Sequential(
    nn.Linear(4, 16),
    nn.ReLU(),
    nn.Dropout(p=0.3),
    nn.Linear(16, 1)
)

# L2 regularization through weight decay
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

print("Regularized Neural Network:")
print(model)

print("\nOptimizer:")
print(optimizer)
