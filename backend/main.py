from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import io, base64, os
from huggingface_hub import hf_hub_download

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = ["AbdomenCT", "BreastMRI", "ChestCT", "ChestXray", "Hand", "HeadCT"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Download weights from HF if not present
WEIGHTS_PATH = "model/best_resnet18_medmnist.pth"

def ensure_weights():
    if not os.path.exists(WEIGHTS_PATH):
        print("Downloading model weights from Hugging Face...")
        os.makedirs("model", exist_ok=True)
        hf_hub_download(
            repo_id=os.getenv("HF_REPO_ID", "your-username/xai-medical-backend"),
            filename="model/best_resnet18_medmnist.pth",
            repo_type="space",
            local_dir=".",
        )
        print("Weights downloaded!")

ensure_weights()

# Load model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
model.eval()
model = model.to(DEVICE)
print("Model loaded!")

# Grad-CAM
class GradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer = model.layer4[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        output[0, class_idx].backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        return cam.squeeze().cpu().numpy()

grad_cam = GradCAM(model)

def overlay_heatmap(cam, original_img):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.cm as cm
    original_img = original_img.resize((224, 224)).convert('RGB')
    colormap = cm.get_cmap('jet')
    heatmap = (colormap(cam)[:, :, :3] * 255).astype(np.uint8)
    blended = Image.blend(original_img, Image.fromarray(heatmap), alpha=0.45)
    buf = io.BytesIO()
    blended.save(buf, format='PNG')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    input_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(input_tensor)
    probs = F.softmax(logits, dim=1).squeeze().tolist()
    pred_idx = int(torch.argmax(logits).item())
    input_grad = TRANSFORM(image).unsqueeze(0).to(DEVICE).requires_grad_(True)
    cam = grad_cam.generate(input_grad, class_idx=pred_idx)
    heatmap_b64 = overlay_heatmap(cam, image)
    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": round(probs[pred_idx] * 100, 2),
        "probabilities": {CLASS_NAMES[i]: round(p * 100, 2) for i, p in enumerate(probs)},
        "heatmap": heatmap_b64,
    }

@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}