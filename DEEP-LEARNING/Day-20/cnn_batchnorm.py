
import torch
import torch.nn as nn

class CNNWithBatchNorm(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, padding=1
        )

        self.bn1 = nn.BatchNorm2d(32)

        self.relu = nn.ReLU()

        self.pool = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        self.bn2 = nn.BatchNorm2d(64)

        self.fc = nn.Linear(64 * 8 * 8, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = torch.flatten(x, start_dim=1)

        x = self.fc(x)

        return x


model = CNNWithBatchNorm()

# Batch of 16 RGB images, each 32x32
images = torch.randn(16, 3, 32, 32)

outputs = model(images)

print("Input Shape:", images.shape)
print("Output Shape:", outputs.shape)
print(model)
