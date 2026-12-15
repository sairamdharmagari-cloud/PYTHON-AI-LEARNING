import torch 
import torch.nn as nn
import torch.optim as optim

# Select device

device= torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Generate Trainig data
X = torch.linspace(1,100,100).reshape(-1,1)
y = 3 * X + 2

# Move X and y to device
X = X.to(device)
y = y.to(device)

# Create model 
model = nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

#  Move model to device
model = model.to(device)

# Create Loss function
loss_founction = nn.MSELoss()

optimizier = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)
epochs = 500

for epoch in range(epochs):

    output = model(X)

    loss= loss_founction(output , y)

    loss.backward()

    optimizier.step()

# Evaluate Model

model.eval()

with torch.no_grad():

    input = torch.tensor(
        [[10]],dtype=torch.float32,
        device=device
    )

    prediction = model(input)


print("\nInput:", 10)
print("Predicted Output:", prediction.item())
print("Actual Output:", 32)