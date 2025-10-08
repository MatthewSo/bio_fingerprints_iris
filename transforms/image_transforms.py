from torchvision import transforms


training_transform = transforms.Compose([
    transforms.RandomRotation(35),
    transforms.RandomResizedCrop(size=224, scale=(0.1, 1.0)),
    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5),
    transforms.ToTensor(),
])


testing_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])