import os
from PIL import Image
from torch.utils.data import Dataset
from config import CLASSES

class DefectDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        # Walk through each class folder
        for label, class_name in enumerate(CLASSES):
            class_path = os.path.join(root_dir, class_name)
            if not os.path.exists(class_path):
                continue
            for img_file in os.listdir(class_path):
                if img_file.lower().endswith(('.jpg', '.png', '.bmp')):
                    self.samples.append((
                        os.path.join(class_path, img_file),
                        label
                    ))

        print(f"Found {len(self.samples)} images in {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label