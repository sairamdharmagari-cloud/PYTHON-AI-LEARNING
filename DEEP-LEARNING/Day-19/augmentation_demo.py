import torch
from torchvision import datasets ,transforms
from torch.utils.data import DataLoader

# Define image transfermations
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomCrop(32,padding=4),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914,0.4822,0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

#  Load CIFAR-10 training dataset
train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=train_transform
)

# create dataloder
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

# Get one batch
images ,labels =next(iter(train_loader))

print("Image batch shape:", images.shape)
print("Labels batch shape:",labels.shape)

print("First image shape:",images[0].shape)
print("First image label:",labels[0].item())

print("Data augmentation completed! ")

