import torch
import torch.nn as nn
import torch.optim as optim

# Training Data : y = 2x + 1 
X = torch.tensor([[1.0],[2.0],[3.0],[4.0],[5.0]])
y = torch.tensor([[3.0],[5.0],[7.0],[9.0],[11.0]])

# Create Model
model = nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

# Loss nd Optimizer
loss_function = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)

# Training
epochs = 500

for epoch in range(epochs):

    predictions = model(X)

    loss = loss_function(predictions,y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch +1 ) % 100 == 0:
        print(
            f"Epoch:{epoch+1},"
            f"Loss: {loss.item():.6f}")

# Save Learned Parameters
torch.save(model.state_dict(),"my_model.pth")

print("\n Model saved successfully")

