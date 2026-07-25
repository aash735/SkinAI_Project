
import os
import pandas as pd
from PIL import Image

from torch.utils.data import Dataset


class SkinDataset(Dataset):

    def __init__(self, csv_file, image_dir, transform=None):

        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform

        self.classes = sorted(self.data["dx"].unique())

        self.class_to_idx = {
            cls: idx for idx, cls in enumerate(self.classes)
        }

        self.data["label"] = self.data["dx"].map(self.class_to_idx)


    def __len__(self):
        return len(self.data)


    def __getitem__(self, idx):

        row = self.data.iloc[idx]

        image_name = row["image_id"] + ".jpg"

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        image = Image.open(image_path).convert("RGB")

        label = row["label"]

        if self.transform:
            image = self.transform(image)

        return image, label
