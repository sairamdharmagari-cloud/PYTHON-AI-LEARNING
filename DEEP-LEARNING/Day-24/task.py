import torch 
import torch.nn as nn
import torch.optim as optim

X = torch.arange(1,101).float().reshape(-1,1)
y = 3 * X + 2

# model arch
model= nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

loss_function = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)
# training
epochs = 500

for epoch in range(epochs):

    predictions = model(X)

    loss = loss_function(predictions,y)

    optimizer.zero_grad()
    loss.backward()

    optimizer.step()

    if(epoch+1) % 100 ==0 :
        print(
            f"Epoch: {epoch+1}/{epochs},"
            f"Loss:{loss.item():.6f}"
        )

# Save learned parameters
torch.save(model.state_dict(),"task_model.pth")

print("\nModel saved successfully!")
print("File: task_model.pth")



# Load Saved model parameters
state = torch.load(
    "task_model.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state)

# evaluation mode
model.eval()

# New input

new_input = torch.tensor([[10.0]])

# Make prediction
with torch.no_grad():
    prediction=model(new_input)

print("Input:", new_input.item())
print("Predicted Output:",prediction.item())

