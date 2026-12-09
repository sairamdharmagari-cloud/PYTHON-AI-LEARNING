
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader, Subset


# 1. Select device

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# 2. Load pretrained ResNet18

weights = ResNet18_Weights.DEFAULT
transform = weights.transforms()

# Load CIFAR-10 training dataset
train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# Load CIFAR-10 testing dataset
test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Use smaller subsets for faster training
train_dataset = Subset(train_dataset, range(2000))
test_dataset = Subset(test_dataset, range(500))


# 3. Create DataLoaders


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

# 4. Load ResNet18 model

model = resnet18(weights=weights)

# Freeze all pretrained parameters
for parameter in model.parameters():
    parameter.requires_grad = False

# Unfreeze layer4 for fine-tuning
for parameter in model.layer4.parameters():
    parameter.requires_grad = True

# Replace final classification layer
input_features = model.fc.in_features
model.fc = nn.Linear(input_features, 10)

# Move model to device
model = model.to(device)

# 5. Define loss function


loss_function = nn.CrossEntropyLoss()


# 6. Define optimizer

optimizer = optim.Adam([
    {
        "params": model.layer4.parameters(),
        "lr": 0.00001
    },
    {
        "params": model.fc.parameters(),
        "lr": 0.0001
    }
])


# 7. Train the model


epochs = 2

for epoch in range(epochs):

    model.train()

    # Keep pretrained backbone BatchNorm layers in evaluation mode.
    # The layer4 weights can still receive gradients and update.
    for name, module in model.named_children():
        if name != "fc":
            module.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = loss_function(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()

        # Update trainable parameters
        optimizer.step()

        total_loss += loss.item()

        # Calculate training accuracy
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {average_loss:.4f} "
        f"Accuracy: {accuracy:.2f}%"
    )


# 8. Evaluate the model


model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

test_accuracy = 100 * correct / total

print("\nFine-Tuned Test Accuracy:",
      round(test_accuracy, 2), "%")

# 9. Save the fine-tuned model

torch.save(
    model.state_dict(),
    "resnet18_finetuned_cifar10.pth"
)

print("\nFine-tuned model saved successfully!")


# 10. Display trainable parameters

print("\nTrainable Parameters:")

for name, parameter in model.named_parameters():

    if parameter.requires_grad:
        print(name)
