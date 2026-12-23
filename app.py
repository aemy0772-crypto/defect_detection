import streamlit as st
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.transforms import functional as TF
from PIL import Image

transform = models.ResNet18_Weights.DEFAULT.transforms()

@st.cache_resource
def load_model():
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load("model.pth"))
    model.eval()
    return model

st.title("Casting Defect Detection")
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    m = load_model()
    x = transform(image).unsqueeze(0)

    f = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    f = m.layer4(m.layer3(m.layer2(m.layer1(f))))
    out = m.fc(torch.flatten(m.avgpool(f), 1))
    probs = out.softmax(1)[0]
    pred = probs.argmax().item()

    grads = torch.autograd.grad(out[0, pred], f)[0]
    cam = F.relu((grads.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear")[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach()

    view = TF.center_crop(TF.resize(image, 256), 224)
    red = Image.new("RGB", view.size, (255, 0, 0))
    heatmap = Image.composite(red, view, TF.to_pil_image(cam * 0.6))

    left, right = st.columns(2)
    left.image(view, caption="Image")
    right.image(heatmap if pred == 0 else view, caption="Model focus")

    if pred == 0:
        st.error(f"Defective ({probs[0].item():.1%})")
    else:
        st.success(f"OK ({probs[1].item():.1%})")