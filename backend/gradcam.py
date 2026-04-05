import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import io, base64

class GradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        # Hook the last conv layer (layer4 in ResNet-18)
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
        
        # Backprop for the target class only
        score = output[0, class_idx]
        score.backward()
        
        # Pool gradients over spatial dims → channel weights
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        
        # Weighted sum of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # Upsample to input size (224x224)
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        return cam.squeeze().cpu().numpy()

def overlay_heatmap(cam: np.ndarray, original_img: Image.Image) -> str:
    """Overlay Grad-CAM heatmap on original image, return as base64 PNG."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    # Resize original to 224x224
    original_img = original_img.resize((224, 224)).convert('RGB')
    
    # Apply colormap to CAM
    colormap = cm.get_cmap('jet')
    heatmap = colormap(cam)[:, :, :3]  # drop alpha
    heatmap = (heatmap * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(heatmap)

    # Blend original + heatmap
    blended = Image.blend(original_img, heatmap_img, alpha=0.45)
    
    # Encode to base64
    buf = io.BytesIO()
    blended.save(buf, format='PNG')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')