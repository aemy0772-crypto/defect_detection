import os
import tkinter as tk
from tkinter import filedialog
import torch
from torch import nn
from torchvision import models
from PIL import Image, ImageTk

os.chdir(os.path.dirname(os.path.abspath(__file__)))

transform = models.ResNet18_Weights.DEFAULT.transforms()
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("model.pth"))
model.eval()

def check_image():
    path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
    if not path:
        return
    image = Image.open(path).convert("RGB")
    with torch.no_grad():
        probs = model(transform(image).unsqueeze(0)).softmax(1)[0]

    photo = ImageTk.PhotoImage(image.resize((350, 350)))
    picture.config(image=photo)
    picture.image = photo
    choice.set("Select defect type")
    advice.config(text="")

    if probs.max() < 0.9:
        result.config(text=f"Check manually ({probs.max().item():.1%})", fg="orange")
    elif probs[0] > probs[1]:
        result.config(text=f"Defective ({probs[0].item():.1%})", fg="red")
    else:
        result.config(text=f"OK ({probs[1].item():.1%})", fg="green")

window = tk.Tk()
window.title("Casting Defect Detection")
window.geometry("500x750")

tk.Button(window, text="Choose Image", font=("Arial", 14), command=check_image).pack(pady=20)
picture = tk.Label(window)
picture.pack()
result = tk.Label(window, font=("Arial", 22, "bold"))
result.pack(pady=20)
solutions = {
    "Blowhole": "السبب: غازات محبوسة أو رطوبة في الرمل\nالحل: تجفيف القالب وتحسين التهوية",
    "Shrinkage": "السبب: انكماش المعدن وهو بيتجمد\nالحل: تحسين المغذيات (risers) وضبط حرارة الصب",
    "Crack": "السبب: تبريد غير منتظم وإجهادات\nالحل: تبريد أبطأ ومتساوي",
    "Flash / Burrs": "السبب: القالب مش مقفول كويس\nالحل: إحكام القالب وصنفرة الزوائد",
    "Scratch": "السبب: سوء تداول أو تشغيل\nالحل: مراجعة طريقة النقل وأدوات القطع",
}

def show_solution(name):
    advice.config(text=solutions[name])

choice = tk.StringVar(value="Select defect type")
tk.OptionMenu(window, choice, *solutions, command=show_solution).pack()
advice = tk.Label(window, font=("Arial", 12), wraplength=450)
advice.pack(pady=10)

window.mainloop()