import gradio as gr
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from app.models.segmentation_model import DefectClassifier
from app.utils.gradcam import GradCAM
from app.logger import logger
from config import CLASSES, DEVICE, MODEL_SAVE_PATH

# Load model once
print("Loading model...")
model = DefectClassifier(pretrained=False)
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()
print("Model loaded!")

# Initialize Grad-CAM
gradcam = GradCAM(model)

# Transforms for inference
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def predict(image):
    if image is None:
        return "Please upload an image!", None

    try:
        # Convert to PIL
        pil_image = Image.fromarray(image).convert("RGB")
        original_np = np.array(pil_image.resize((224, 224)))

        # Prepare tensor
        tensor = transform(pil_image).unsqueeze(0)  # [1, 3, 224, 224]

        # Get prediction + Grad-CAM
        cam, class_idx = gradcam.generate(tensor)

        # Get confidence scores
        with torch.no_grad():
            output = model(tensor.to(DEVICE))
            probs = torch.softmax(output, dim=1)[0]

        predicted_class = CLASSES[class_idx]
        confidence = probs[class_idx].item() * 100

        # Generate overlay
        overlay = gradcam.overlay_heatmap(original_np, cam)

        # Build result label
        result = f"🔍 Defect Type: {predicted_class.upper().replace('_', ' ')}\n"
        result += f"📊 Confidence: {confidence:.2f}%\n\n"
        result += "All class probabilities:\n"
        for i, cls in enumerate(CLASSES):
            bar = "█" * int(probs[i].item() * 20)
            result += f"{cls:<20} {probs[i].item()*100:5.1f}% {bar}\n"

        return result, overlay

    except Exception as e:
        return f"Error: {str(e)}", None

def build_ui():
    with gr.Blocks(title="Surface Defect Detection", theme=gr.themes.Soft()) as demo:

        gr.Markdown("""
        # 🔬 Surface Defect Detection System
        Upload a steel surface image — the model detects the defect type and
        **highlights where it looked** using Grad-CAM visualization.
        """)

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="Upload Surface Image")
                submit_btn = gr.Button("Detect Defect 🔍", variant="primary", size="lg")

            with gr.Column():
                result_text = gr.Textbox(label="Detection Result", lines=12)
                gradcam_output = gr.Image(label="Grad-CAM Heatmap (Red = Model focused here)")

        submit_btn.click(
            fn=predict,
            inputs=image_input,
            outputs=[result_text, gradcam_output]
        )

        gr.Markdown("""
        ### Defect Types
        - **Crazing** — Fine surface cracks
        - **Inclusion** — Foreign material embedded in surface
        - **Patches** — Irregular surface patches
        - **Pitted Surface** — Small holes or pits
        - **Rolled-in Scale** — Scale pressed into surface
        - **Scratches** — Linear surface scratches
        """)

    return demo