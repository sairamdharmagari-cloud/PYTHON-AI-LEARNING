import torch
import torch.nn as nn

model = nn.Linear(2,1)

X = torch.tensor([
    [1.0, 2.0],
    [2.0, 3.0],
    [3.0, 4.0]
])

y = torch.tensor([
    [5.0],
    [8.0],
    [11.0]
])

# Loss function
loss_function = nn.MSELoss()

# Optimizer with L2 regularization
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    weight_decay=0.01
)

# Forward propagation
predictions = model(X)

# calc loss
loss = loss_function(predictions,y)

# Backprop
optimizer.zero_grad()
loss.backward()

# update weights
optimizer.step()

print("Original Loss:", loss.item())
print("Learned Weights:", model.weight)
print("Learned Bias:", model.bias)
print("L2 regularization applied through weight_decay")