import torch 
import torch.nn as nn

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)

# Create neural network
model = nn.Sequential(
    nn.Linear(10,32),
    nn.ReLU(),
    nn.Linear(32,2)
)

# Move model to device
model = model.to(device)


# Create input tensor on the same device
X = torch.randn(5,10).to(device)

# Forward Prop
output = model(X)

print("Input Shape:" , X.shape)
print("Output Shape:" , output.shape)

print("Model Device:", next(model.parameters()).device)
print("Input Device:", X.device)
print("Output Device:", output.device)

