
import torch
import torch.nn as nn
import torch.optim as optim

# Training data
X = torch.arange(1, 101).float().reshape(-1, 1)
y = 3 * X + 2

# Create neural network
model = nn.Sequential(
    nn.Linear(1, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)

# Loss and optimizer
loss_function = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training
epochs = 500

for epoch in range(epochs):
    predictions = model(X)
    loss = loss_function(predictions, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.6f}")

# Save trained model
torch.save(model.state_dict(), "deployment_model.pth")

print("\nModel trained and saved successfully!")
