from torch.utils.data import Dataset
from PIL import Image
import os
import pandas as pd
import numpy as np

class XRaySynthDataset(Dataset):
    def __init__(self, image_dir, keypoint_dir, transform=None):
        self.image_dir = image_dir
        self.keypoint_dir = keypoint_dir
        self.transform = transform
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(".png")])
        self.keypoints = {f.split("_")[0]: f for f in os.listdir(keypoint_dir) if f.endswith(".csv")}

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        keypoint_name = self.keypoints.get(img_name.split(".")[0], None)

        image = Image.open(img_path).convert("L")
        height, width = image.size

        keypoints = np.loadtxt(os.path.join(self.keypoint_dir, keypoint_name), delimiter=",") if keypoint_name else np.zeros((33, 2))
        
        # Normalize
        keypoints[:, 0] /= width
        keypoints[:, 1] /= height

        if self.transform:
            image = self.transform(image)

        return {
            "image": torch.tensor(np.array(image)).float() / 255.0,
            "keypoints": torch.tensor(keypoints).float(),
            "name": img_name
        }