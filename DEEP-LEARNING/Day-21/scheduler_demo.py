import torch 
import torch.nn as nn

torch.manual_seed(42)

# training data
X = torch.linspace(1,10,100).reshape(-1,1)
y = 2 * X + 1

# model
model=nn.Linear(1,1)

# loss func
loss_function = nn.MSELoss()

# optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1
)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=10,
    gamma=0.5
)

epochs = 30

for epoch in range(epochs):

    predictions = model(X)

    loss =loss_function(predictions,y)

    optimizer.zero_grad()

    loss.backward()
# Update learning rate
    optimizer.step()

    if (epoch+1)% 5== 0:
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch: {epoch+1},"
            f"Loss: {loss.item():.6f},"
            f"LR: {current_lr:.5f}"

        )

print("\n Training Completed !")

