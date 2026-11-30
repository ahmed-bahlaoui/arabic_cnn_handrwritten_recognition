from pathlib import Path

import gradio as gr
import torch
import torchvision.transforms as transforms
from model import cnn_model
from PIL import Image, ImageOps

# 1. Load your trained PyTorch model
WORKDIR = Path.cwd()
MODEL_DIR = WORKDIR / "models"

state_dict = torch.load(MODEL_DIR  / "arabic_char_model.pth", weights_only=True, map_location=torch.device('cpu'))
cnn_model.load_state_dict(state_dict)
cnn_model.eval()

# Standard 28 Arabic letters 
LABELS = [
    "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص",
    "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي"
]

# Define preprocessing matching your training pipeline
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((32, 32)),  # Update to your model's expected input size (e.g., 28x28 or 32x32)
    transforms.ToTensor(),
    #transforms.Normalize((0.5,), (0.5,))
])

def predict(sketch_dict):
    if sketch_dict is None or sketch_dict["composite"] is None:
        return {}

    # 1. Flatten RGBA transparency onto a solid white background
    rgba = sketch_dict["composite"].convert("RGBA")
    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    img = Image.alpha_composite(white_bg, rgba).convert("L")

    # 2. Invert so background = 0 (black) and ink = 255 (white)
    img = ImageOps.invert(img)

    # Return empty if the canvas is completely blank
    if img.getbbox() is None:
        return {}

    # 3. (Optional) If trained on AHCD, uncomment the line below:
    # img = img.transpose(Image.TRANSPOSE)

    # Preprocess and add batch dimension: (1, 1, H, W)
    tensor = transform(img).unsqueeze(0) # type: ignore

    with torch.no_grad():
        logits = cnn_model(tensor)
        probs = torch.nn.functional.softmax(logits, dim=1)[0]

    return {LABELS[i]: float(probs[i]) for i in range(len(LABELS))}

# 3. Launch the UI
demo = gr.Interface(
    fn=predict,
    inputs=gr.Sketchpad(type="pil", label="Draw an Arabic Letter"),
    outputs=gr.Label(num_top_classes=5, label="Top Predictions"),
    title="Arabic Handwritten Character Recognition",
    live=True  # Updates predictions automatically as you draw
)

if __name__ == "__main__":
    demo.launch(share=True)