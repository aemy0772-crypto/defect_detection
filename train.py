import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models

torch.manual_seed(42)

weights = models.ResNet18_Weights.DEFAULT
dataset = datasets.ImageFolder("casting_data/casting_data/train", transform=weights.transforms())

val_size = int(0.2 * len(dataset))
train_data, val_data = random_split(dataset, [len(dataset) - val_size, val_size])
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32)

model = models.resnet18(weights=weights)
for param in model.parameters():
    param.requires_grad = False
for param in model.layer4.parameters():
    param.requires_grad = True
model.fc = nn.Linear(model.fc.in_features, 2)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.0001)

for epoch in range(3):
    model.train()
    for i, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        if i % 20 == 0:
            print(f"epoch {epoch+1} batch {i}/{len(train_loader)} loss {loss.item():.3f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in val_loader:
            correct += (model(images).argmax(1) == labels).sum().item()
    print(f"epoch {epoch+1} validation accuracy {correct / len(val_data):.3f}")

    torch.save(model.state_dict(), "model.pth")