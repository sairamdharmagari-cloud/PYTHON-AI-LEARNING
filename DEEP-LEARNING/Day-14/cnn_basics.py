
import torch
import torch.nn as nn

# 1. Create a CNN model
class CNNModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Convolution layer
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=8,
            kernel_size=3,
            padding=1
        )

        # Activation function
        self.relu = nn.ReLU()

        # Max pooling
        self.pool = nn.MaxPool2d(
            kernel_size=2
        )

        # Fully connected layer
        self.fc = nn.Linear(8 * 14 * 14, 10)

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        # Flatten feature maps
        x = torch.flatten(x, start_dim=1)

        # Classification output
        x = self.fc(x)

        return x


# 2. Create model
model = CNNModel()

# 3. Create sample image
input_image = torch.randn(1, 1, 28, 28)

# 4. Make prediction
output = model(input_image)

print("Input Shape:", input_image.shape)
print("Output Shape:", output.shape)
print("CNN Output:", output)

print("\nCNN Model:")
print(model)
