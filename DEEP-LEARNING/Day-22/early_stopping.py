import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset , random_split

torch.manual_seed(42)

X = torch.linspace(1,10,100).reshape(-1,1)
y = 2 * X + 1

dataset = TensorDataset(X,y)

# Split into training and validation datasets

train_size = 80
val_size = 20

train_dataset ,val_dataset = random_split(
    dataset,
    [train_size,val_size]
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

# Create model
model = nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

loss_function = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Early stopping settings
epochs = 200
patience = 10

best_val_loss = float("inf")
counter = 0

for epoch in range(epochs):

    model.train()

    train_loss = 0.0

    for batch_X, batch_y in train_loader:

        predictions = model(batch_X)

        loss = loss_function(predictions,batch_y)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    # Validation
    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for batch_X ,batch_y in val_loader:

            predictions = model(batch_X)

            loss = loss_function(predictions , batch_y)

            val_loss += loss.item()

    train_loss /= len(train_loader)
    val_loss /= len(val_loader)

    print(
        f"Epoch : {epoch+1},"
        f"Train Loss:{train_loss:.4f},"
        f"Val Loss:{val_loss:.4f}"
    )

# Early stopping logic
if val_loss < best_val_loss:

    best_val_loss = val_loss
    counter=0
else:
    counter += 1

if counter >= patience:

    print("\n Early stopping triggerd")
    

print("\n Training completed")
print("Best Val Loss:", best_val_loss)

