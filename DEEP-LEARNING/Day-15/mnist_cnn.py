import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets , transforms
from torch.utils.data import DataLoader

# Select Device

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(device)

# conver images into tensors
transform = transforms.ToTensor()

#  Download and load MNIST training dataset
train_dataset = datasets.MNIST(
    root="./ data",
    train=True,
    download=True,
    transform=transform
)
# MINST testing
test_dataset = datasets.MNIST(
    root="./ data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True

)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=True
)

# Build CNN Architecture

class MNIST_CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            # 1st Conv
            nn.Conv2d(1,16,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 2nd Conv
            nn.Conv2d(16,32,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*7*7,128),
            nn.ReLU(),
            nn.Linear(128,10)
        )
    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x

# create model
model = MNIST_CNN().to(device)

# Define loss function
loss_function = nn.CrossEntropyLoss()

# Define optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)
# Train the CNN

epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0.0
    correct = 0
    total=0

    for images ,labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # forward prop
        outputs = model(images)

        # Calc loss

        loss = loss_function(outputs,labels)

        # Clear Gradient
        optimizer.zero_grad()

        # Bck prop
        loss.backward()

        # update paramerter
        optimizer.step()

        total_loss += loss.item()

        # Get Predicted Classes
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

# 11. Evaluate on test dataset
model.eval()

correct =0 
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

test_accuracy = 100* correct / total

print("\n Final Test Accuracy", round(test_accuracy,2),"%")

#  Predict one test image

image ,actual_label = test_dataset[0]

image = image.unsqueeze(0).to(device)

model.eval()

with torch.no_grad():
    output = model(image)

    predicted_label = output.argmax(dim=1).item()

print("\nSingle Image Prediction")
print("Actual Digit:", actual_label)
print("Predicted Digit:", predicted_label)




