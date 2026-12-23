import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models
from sklearn.metrics import confusion_matrix, classification_report

weights = models.ResNet18_Weights.DEFAULT
test_data = datasets.ImageFolder("casting_data/casting_data/test", transform=weights.transforms())
test_loader = DataLoader(test_data, batch_size=32)

model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("model.pth"))
model.eval()

y_true, y_pred = [], []
with torch.no_grad():
    for images, labels in test_loader:
        y_true += labels.tolist()
        y_pred += model(images).argmax(1).tolist()

print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred, target_names=test_data.classes, digits=3))