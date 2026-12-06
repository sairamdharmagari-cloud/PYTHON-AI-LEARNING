import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets , transforms
from torch.utils.data import DataLoader

# select CPU or GPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Normalize CIFAR-10 images
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914,0.4822,0.4465),
        (0.2470,0.2435,.02616)
    )
])

# Load Training Dataset
train_dataset = datasets.CIFAR10(
    root= "/.data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.CIFAR10(
    root="/.data",
    train=False,
    download=True,
    transform=transform
)

# Class Names
classes = [
    "Airplane", "Automobile", "Bird", "Cat",
    "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"
]

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0
)

# Build CNN

class CIFAR10_CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3 ,32 ,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(3 ,64 ,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(3 ,128 ,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*4*4,256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256,10)
        )

    def forward(self ,x):
        x=self.features(x)
        x=self.classifer(x)

        return x

# Create model
model = CIFAR10_CNN().to(device)

# Loss function
loss_function = nn.CrossEntropyLoss()

# optimizer

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# Train model
epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss =0
    correct = 0
    total = 0

    for images ,labels in train_loader:

        images =images.to(device)
        labels = labels.to(device)

        outputs= model(images)

        loss = loss_function(outputs , labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        # clac predictions
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{epochs}]"
        f"Loss:{avg_loss:.4f}"
        f"Accuracy:{accuracy:.2f}%"
    )

# tets model
model.eval()

correct=0
total=0

with torch.no_grad():

    for images ,labels in test_loader:

        images = images.to(device)
        labels = labels.to (device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().items()
        total += labels.size(0)

test_accuracy =100 * correct /total
print("\n Fianl Test Accuracy:", round(test_accuracy,2),"%")

# print 5 images
print("\n Five Image Predictiond:")

model.eval()

with torch.no_grad():

    for i in range(5):

        image, actual_label = test_dataset[i]

        image = image.unsqueeze(0).to(device)

        output = model(image)

        predicted_label = output.argamx(dim=1).item()

        print(
            "Actual:",classes[actual_label],
            " Predicted:",classes[predicted_label]
        )