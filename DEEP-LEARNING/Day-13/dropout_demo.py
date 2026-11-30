import torch
import torch.nn as nn

torch.manual_seed(42)

model = nn.Sequential(
    nn.Linear(4,8),
    nn.ReLU(),
    nn.Dropout(p=0.5),
    nn.Linear(8,1)
)

X= torch.tensor([
    [1.0,2.0,3.0,4.0]
])

# Training model
model.train()

train_output = model(X)

print("Training Mode Output:")
print(train_output)

# Evaluation mode
model.eval()

with torch.no_grad():
    eval_output = model(X)

print("\n Evaluation Mode Output:")
print(eval_output)