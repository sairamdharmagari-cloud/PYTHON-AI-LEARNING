import torch 
import torch.nn as nn

X = torch.linspace(1,10,100).reshape(-1,1)
y = 3 * X + 1

model=nn.Linear(1,1)

loss_function = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.1
)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=20,
    gamma=0.5
)

epochs = 100

for epoch in range(epochs):

    predictions = model(X)

    loss= loss_function(predictions,y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    # update scheduler
    scheduler.step()
 # Print loss and learning rate every 20 epochs
    if (epoch+1) %20 == 0:
        current_lr =optimizer.param_groups[0]["lr"]

        print(
            f"Epoch:{epoch+1},"
            f"Loss: {loss.item():.6f},"
            f"LR:{current_lr:.5f}"
        )

model.eval()

with torch.no_grad():

    test_input = torch.tensor([[10.0]])

    predictions= model(test_input)

    print("\n Actual Output:" , 32)
    print("Predicted Output:",predictions.item())

    print("\n Trianing completed")
