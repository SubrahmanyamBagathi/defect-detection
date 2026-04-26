import torch
import torch.nn.functional as F
import numpy as np
import cv2
from config import DEVICE

class GradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        """
        Hook into the last conv layer of ResNet50.
        Forward hook captures feature maps (activations).
        Backward hook captures gradients.
        """
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        # Last conv layer in ResNet50 is layer4[-1].conv3
        target_layer = self.model.features[-1][-1].conv3
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate(self, image_tensor, class_idx=None):
        """
        Generate Grad-CAM heatmap for given image.
        image_tensor: [1, 3, 224, 224]
        class_idx: which class to explain (None = predicted class)
        """
        self.model.eval()
        image_tensor = image_tensor.to(DEVICE)
        image_tensor.requires_grad = True

        # Forward pass
        output = self.model(image_tensor)

        # Use predicted class if not specified
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Zero gradients
        self.model.zero_grad()

        # Backward pass for target class
        target = output[0][class_idx]
        target.backward()

        # Grad-CAM calculation
        # Global average pool the gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # [1, 2048, 1, 1]

        # Weight the activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [1, 1, 7, 7]

        # ReLU — only keep positive influences
        cam = F.relu(cam)

        # Normalize to 0-1
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to 224x224
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        return cam, class_idx

    def overlay_heatmap(self, original_image_np, cam):
        """
        Overlay Grad-CAM heatmap on original image.
        original_image_np: numpy array [224, 224, 3] values 0-255
        cam: numpy array [224, 224] values 0-1
        Returns: overlay image as numpy array
        """
        # Convert cam to heatmap (blue=low, red=high attention)
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam),
            cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Blend heatmap with original image
        overlay = 0.5 * original_image_np + 0.5 * heatmap
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        return overlay