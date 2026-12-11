import torch
import torch.nn as nn

# Sample batch: 4 Samples , 3 features

X = torch.tensor([
    [2.0,20.0,200.0],
    [4.0,40.0,400.0],
    [6.0,60.0,600.0],
    [8.0,80.0,800.0]
])

print(X)

# Batch Normalization for 3 features
batch_norm = nn.BatchNorm1d(3)

# Trainig mode
batch_norm.train()

# Apply Batch Normalization

normalized = batch_norm(X)

print("\n Normalized Output:")
print(normalized)

print("\n Output Mean:")
print(normalized.mean(dim=0))

print("\n Output Variance:")
print(normalized.var(dim=0,unbiased=False))