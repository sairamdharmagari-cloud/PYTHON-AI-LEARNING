
import torch
import torch.nn as nn


class MyCNN(nn.Module):

    def __init__(self):
        super().__init__()

        
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        
        self.relu = nn.ReLU()

        
        self.pool = nn.MaxPool2d(kernel_size=2)

        
        self.fc = nn.Linear(16 * 32 * 32, 5)

    def forward(self, x):

        
        x = self.conv1(x)

        
        x = self.relu(x)

        
        x = self.pool(x)

        
        x = torch.flatten(x, start_dim=1)

        
        x = self.fc(x)

        return x


# Create CNN model
model = MyCNN()

# Create sample RGB image
sample = torch.randn(1, 3, 64, 64)

# Make prediction
output = model(sample)

print("Input Shape:", sample.shape)
print("Output Shape:", output.shape)
print("Output:", output)

