

import torch

# paths

DATA_DIR = "data/NEU-DET"
TRAIN_DIR = f"{DATA_DIR}/train/images"
VAL_DIR = f"{DATA_DIR}/validation/images" 

# classes

CLASSES = [
    
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]     

NUM_CLASSES = len(CLASSES)


# training

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 0.001
IMAGE_SIZE = 224

# model

MODEL_NAME = 'resnet50'
PRETRAINED = True

# save

MODEL_SAVE_PATH = "best_model.pth"  