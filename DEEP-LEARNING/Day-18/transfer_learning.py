import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets , transforms
from torchvision.models import resnet18 , ResNet18_Weights

from torch.utils.data import DataLoader ,Subset

# 1. Select CPU or GPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)

# 2. Load pretrained ResNet18 weights
weights = ResNet18_Weights.DEFAULT

# Use the preprocessing expected by pretrained ResNet18
transform = weights.transforms()

# 3. Load CIFAR-10 training dataset
train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# 4. Load CIFAR-10 testing dataset
test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# 5. Use smaller subsets for this beginner exercise

train_dataset = Subset(
    train_dataset,
    range(2000)
)

test_dataset = Subset(
    test_dataset,
    range(500)
)

# 6. Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# 7. Load pretrained ResNet18

model = resnet18(weights=weights)


# 8. Freeze all pretrained parameters
for parameter in model.parameters():
    parameter.requires_grad = False

# 9. Replace the final classification layer
input_features = model.fc.in_features

model.fc = nn.Linear(
    input_features,
    10
)

# 10. Move model to device
model = model.to(device)

# 11. Define loss function

loss_function = nn.CrossEntropyLoss()

# 12. Train only the new classifier
optimizer = optim.Adam(
    model.fc.parameters(),
    lr=0.001
)

# 13. Training

epochs = 2

for epoch in range(epochs):

    model.train()

     # Keep pretrained feature extractor in evaluation mode.
    # This also prevents its BatchNorm running statistics
    # from changing during feature extraction.

    for name , module in model.named_children():
        if name != "fc":
            module.eval()

    total_loss =0.0
    correct =0
    total = 0

    for images ,labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward propagation
        outputs = model(images)
        # Calculate loss
        loss = loss_function(outputs,labels)
        # Clear gradients
        optimizer.zero_grad()
        # Backpropagation
        loss.backward()
        # Update classifier parameters
        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        average_loss = total_loss /len(train_loader)
        accuracy = 100* correct / total

        print(
            f"Epoch [{epoch + 1}/{epochs}]"
            f"Loss:{average_loss:.4f}"
            f"Accuracy:{accuracy:.2f}"
        )

     
# 14. Evaluate the model
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images ,labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

test_accuracy = 100 * correct /total

print(
    "\n Final Test Accuracy: ",
    round(test_accuracy,2),"%"
)    

# 15. Save trained model

torch.save(
    model.state_dict(),
    "resnet18_cifar10.pth"
)

print("Transfer learning model saved successfully!")