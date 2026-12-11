
import torch
import torch.nn as nn


# Create a neural network with Batch Normalization
class MyNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        # First Linear layer: 5 input features -> 16 neurons
        self.fc1 = nn.Linear(5, 16)

        # Batch Normalization for 16 features
        self.bn1 = nn.BatchNorm1d(16)

        # ReLU activation
        self.relu1 = nn.ReLU()

        # Second Linear layer: 16 -> 8 neurons
        self.fc2 = nn.Linear(16, 8)

        # Batch Normalization for 8 features
        self.bn2 = nn.BatchNorm1d(8)

        # Second ReLU activation
        self.relu2 = nn.ReLU()

        # Final output layer: 8 -> 2
        self.fc3 = nn.Linear(8, 2)

    def forward(self, x):

        # First layer
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        # Second layer
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        # Output layer
        x = self.fc3(x)

        return x


# Create model
model = MyNetwork()

# 10 samples with 5 features each
input_data = torch.randn(10, 5)

# Get predictions
output = model(input_data)

# Display results
print("Input Shape:", input_data.shape)
print("Output Shape:", output.shape)

print("\nModel Architecture:")
print(model)

print("\nOutput:")
print(output)
