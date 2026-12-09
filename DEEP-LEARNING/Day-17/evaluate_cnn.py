import torch
import torch.nn as nn

import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets , transforms
from torch.utils.data import DataLoader

from sklearn.metrics import(
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(device)

classes =  [
    "Airplane", "Automobile", "Bird", "Cat",
    "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"
]

transform =transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

#  Find Day-16 files
day16_folder = (
    Path(__file__).resolve().parent.parent / "Day-16"
)

data_path = day16_folder / "data"
model_path = day16_folder / "cifar10_cnn.pth"

#  Load CIFAR-10 testing dataset

test_dataset = datasets.CIFAR10(
    root=str(data_path),
    train=False,
    download=True,
    transform=transform
)

# create dataloader
test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0
)

#  Create the same CNN architecture from Day 16

class CIFAR10_CNN(nn.Module):

    def  __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3,32,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64,128,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 *4*4,256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256,10)
        )

    def forward (self ,x):

        x=self.features(x)
        x=self.classifier(x)

        return x



# Load trained model

model = CIFAR10_CNN().to(device)

if not model_path.exists():
    raise FileNotFoundError(
        "Model file not found. Run Day 16 first "
        "and save cifar10_cnn.pth."
    )

# Load trained weights from Day 16
model.load_state_dict(
    torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("Trained CNN loaded successfully!")


# Collect actual and predicted labels

actual_labels =[]
predicted_labels = []

with torch.no_grad():

    for images ,labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        actual_labels.extend(labels.tolist())

        predicted_labels.extend(
            predictions.cpu().tolist()
        )

# Calculate accuracy
accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

print("\n Model Accuracy:",round(accuracy *100,2),"%")

# Print precision, recall and F1-score
print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=list(range(10)),
        target_names=classes,
        zero_division=0
    )
)

# Create confusion matrix
cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=list(range(10))
)

print("\n Confusion Matrix:")
print(cm)

# Display confusion matrix

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

display.plot(
    cmap="Blues",
    xticks_rotation=45
)

plt.title("CIFAR-10 CNN Confusion Matrix")
plt.tight_layout()
plt.show()


print("\nModel evaluation completed!")
       



