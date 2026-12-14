import torch 
import torch.nn as nn

from torch.utils.data import DataLoader ,TensorDataset ,random_split
 
# Generate data
X = torch.linspace(1,100,100).reshape(-1 ,1)
y = 4 * X + 3

dataset =TensorDataset(X,y)

#  Split into 80% training and 20% validatio
train_dataset ,val_dataset = random_split(
    dataset,[80,20]
)

#  Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16
)

#  Create model
model= nn. Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

loss_function = nn.MSELoss()

#  Create loss function and Adam optimizer
optimizer= torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
# Set early stopping variables
best_val_loss = float("inf")
patience = 10
counter  = 0
epochs = 200

# Training loop
for epoch in range(epochs):

    for batch_X ,batch_y in train_loader:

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

            predictions = model(batch_X)

            loss = loss_function(predictions, batch_y)

            total_val_loss += loss.item()

    avg_val_loss = total_val_loss / len(val_loader)

# Save best model and reset counter
if avg_val_loss < best_val_loss:

    best_val_loss = avg_val_loss

    torch.save(
        model.state_dict(),
        "best_challenge_model.pth"
    )

    counter = 0

    print("Best model saved")

    # Increase counter if no improvement

else:
    counter += 1

    print("No improvement. Counter:", counter)

# Stop if patience is reached

if counter >= patience:

    print("\n Early stopping triggerd")
    

# Load best checkpoint

model.load_state_dict(
    torch.load(
        "best_challenge_model.pth",
        weights_only=True
    )
)
model.eval()

print("Best model loaded successfully")

# Predict for x = 10

with torch.no_grad():

    test_input = torch.tensor([[10.0]])

    prediction = model(test_input)


