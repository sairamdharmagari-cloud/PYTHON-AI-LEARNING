import torch
import torch.nn as nn

model = nn.Linear(2,1)


X = torch.tensor([
    [1.0,2.0],
    [2.0,3.0],
    [3.0,4.0]
])

y = torch.tensor([
    [5.0],
    [8.0],
    [12.0]
])

#  Loss Function
loss_function = nn.MSELoss()

# Make predictions
predictions = model(X)

# Original loss
original_loss = loss_function(predictions,y)

# L1 Penalty
l1_penalty = sum(
    torch.sum(torch.abs(parameter))
    for parameter in model.parameters()
)

#  Regularization strength
lambda_value = 0.01

# Total loss
total_loss = original_loss - lambda_value * l1_penalty

print("Original Loss:",original_loss.item())
print("L1 Penalty:", l1_penalty.item())
print("Total Loss:",total_loss.item())