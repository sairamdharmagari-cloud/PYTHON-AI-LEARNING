
import torch
import torch.nn as nn

torch.manual_seed(42)

# TODO 1: Create training data
X = torch.arange(
    1, 101, dtype=torch.float32
).reshape(-1, 1)

y = 2 * X + 1

# TODO 2: Create neural network
model = nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Dropout(p=0.2),
    nn.Linear(16,1)

)

# TODO 3: Create MSE loss function

loss_function = nn.MSELoss()

# TODO 4: Create Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr= 0.001,
    weight_decay = 0.0001
)


# TODO 5: Train for 500 epochs
for epoch in range(500):

    model.train()

    # Forward propagation
    predictions= model(X)

    # Calculate loss
    loss = loss_function(predictions,y)

    # Clear gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update parameters
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print("Epoch:", epoch + 1, "Loss:", loss.item())


# TODO 6: Switch to evaluation mode
model.eval()

# TODO 7: Predict for input 101
with torch.no_grad():

    test_input = torch.tensor([[101.0]])

    # Make prediction
    prediction = model(test_input)


# TODO 8: Print prediction
# Expected output approximately 203

print("Prediction for input 101:",prediction.item())