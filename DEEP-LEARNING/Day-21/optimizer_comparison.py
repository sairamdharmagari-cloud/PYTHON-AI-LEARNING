import torch
import torch.nn as nn

# Reproducible results
torch.manual_seed(42)

X = torch.linspace(1,10,100).reshape(-1,1)
y = 2 * X +1

# sample model
model = nn.Linear(1,1)

# loss function
loss_function = nn.MSELoss()

# Choose an optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

# Train model
epochs = 500

for epoch in range(epochs):

    # Forward prop
    predictions = model(X)

    # calc loss
    loss = loss_function(predictions,y)

    # Clear grad
    optimizer.zero_grad()

    # backprop
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1)% 100 ==0:
        print(
            f"epoch{epoch+1},"
            f"loss:{loss.item():.6f}"
        )

# Test the trained model
model.eval()

with torch.no_grad():
    test_input = torch.tensor([[11.0]])
    prediction = model(test_input)

print("\n Actual value:", 23)
print("Predicted values:", prediction.item())
