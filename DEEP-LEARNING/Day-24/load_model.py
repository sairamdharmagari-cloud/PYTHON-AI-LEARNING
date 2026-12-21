import torch
import torch.nn as nn

# Ṛecreate the same model architecture
model = nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

# Load saved parameters
state = torch.load(
    "my_model.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state)

# Switch to evaluation model
model.eval()

# Make predictions

new_input = torch.tensor([[6.0]])

with torch.no_grad():

    prediction= model(new_input)

print("Input:",new_input.item())
print("Predicted Output:",prediction.item())