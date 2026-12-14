import torch
import torch.nn as nn

from torch.utils.data import DataLoader , TensorDataset , random_split

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

X = torch.linspace(10,100,100).reshape(-1,1)
y = 3 * X + 1

dataset = TensorDataset(X,y)

train_dataset ,val_dataset = random_split(
    dataset,
    [80,20]
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16
)

model = nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
).to(device)

loss_function = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr= 0.001
)

best_val_loss = float("inf")
epochs = 100

for epoch in range(epochs):

    model.train()

    for batch_X ,batch_y in train_loader:

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        predictions = model(batch_X)

        loss = loss_function(predictions , batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Validation
    model.eval()

    total_val_loss = 0.0

    with torch.no_grad():

        for batch_X ,batch_y in val_loader:

            batch_X = batch_X.to(device)
            batch_y=batch_y.to(device)

            predictions = model(batch_X)

            loss = loss_function(predictions , batch_y)

            total_val_loss += loss.item()

    avg_val_loss = total_val_loss / len(val_loader)

    print(
        f"Epoch:{epoch+1},"
        f"Val Loss:{avg_val_loss:.4f}"
    )

    # Save the best model
    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        torch.save(
            model.state_dict(),
            "best_model.pth"
        )

        print("Best model saved !")
print("\n Training Completed")

# Load the best model
model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

# Test Predictions
with torch.no_grad():

    test_input = torch.tensor(
        [[101.0]], dtype=torch.float32,
        device=device
    )

    prediction = model(test_input)

    print("\nPrediction for 101:", prediction.item())

print("Best model loaded successfully!")
