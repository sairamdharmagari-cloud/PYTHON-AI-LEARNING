import torch

from torchvision import datasets ,transforms
from torch.utils.data import DataLoader

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.6),
    transforms.RandomRotation(15),
    transforms.RandomCrop(32,padding=4),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914,0.4822,0.4465),
        (0.2470, 0.2435, 0.2616)
        
    )
    ])

# Train Dataset
train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=train_transform
)

# Dataloader
train_loader= DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

# get one batch

images ,labels = next(iter(train_loader))

print("Images:",images.shape)
print("Labels:",labels.shape)

print("First image shape:", images[0].shape)
print("First image label:", labels[0].item())

