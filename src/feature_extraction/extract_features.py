import os
import sys
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
import torch.nn as nn


# project root
sys.path.append(
    "/content/drive/MyDrive/SkinAI_Project"
)


from src.data.dataset import SkinDataset
from src.preprocessing.transforms import get_test_transforms

from src.models.resnet50 import ResNet50
from src.models.efficientnet import EfficientNet
from src.models.cnn import CNN



DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


NUM_CLASSES = 7


TEST_CSV = "data/processed/test.csv"

IMAGE_DIR = "data/raw/HAM10000/images"

MODEL_DIR = "models"

FEATURE_DIR = "features"


os.makedirs(
    FEATURE_DIR,
    exist_ok=True
)



# ================================
# LOAD MODEL FIX
# ================================

def load_model(model, path):

    checkpoint = torch.load(
        path,
        map_location=DEVICE
    )

    # handle different checkpoint formats
    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    new_state_dict = {}

    for key, value in checkpoint.items():

        # CNN checkpoint
        if key.startswith("model."):
            new_state_dict[key] = value

        else:
            new_state_dict[key] = value


    model.load_state_dict(
        new_state_dict,
        strict=False
    )


    model.to(DEVICE)

    model.eval()

    return model


    # remove model. prefix
    new_state_dict = {}

    for k,v in checkpoint.items():

        if k.startswith("model."):
            k = k.replace(
                "model.",
                ""
            )

        new_state_dict[k] = v



    model.load_state_dict(
        new_state_dict
    )


    model.to(DEVICE)

    model.eval()


    return model




# ================================
# FEATURE EXTRACTORS
# ================================


class FeatureExtractor(nn.Module):

    def __init__(self, model, name):

        super().__init__()

        self.name = name


        if name == "resnet50":

            self.features = nn.Sequential(
                *list(model.model.children())[:-1]
            )


        elif name == "efficientnet":

            self.features = model.model.features


        elif name == "cnn":

            self.features = nn.Sequential(
                *list(model.children())[:-1]
            )



    def forward(self,x):

        x = self.features(x)


        x = torch.flatten(
            x,
            1
        )

        return x





# ================================
# EXTRACTION
# ================================


def extract(model, loader):

    features = []

    labels = []


    with torch.no_grad():


        for images, y in tqdm(loader):


            images = images.to(
                DEVICE
            )


            output = model(
                images
            )


            features.append(
                output.cpu().numpy()
            )


            labels.extend(
                y.numpy()
            )



    features = np.concatenate(
        features,
        axis=0
    )


    labels = np.array(
        labels
    )


    return features, labels






def main():


    print(
        "Using device:",
        DEVICE
    )



    dataset = SkinDataset(

        csv_file=TEST_CSV,

        image_dir=IMAGE_DIR,

        transform=get_test_transforms()

    )



    loader = DataLoader(

        dataset,

        batch_size=32,

        shuffle=False,

        num_workers=2

    )



    print(
        "Test samples:",
        len(dataset)
    )




    models = {


        "cnn":
        (
            CNN(NUM_CLASSES),
            "best_cnn.pth"
        ),



        "resnet50":
        (
            ResNet50(NUM_CLASSES),
            "best_resnet50.pth"
        ),



        "efficientnet":
        (
            EfficientNet(NUM_CLASSES),
            "best_efficientnet.pth"
        )

    }



    for name,(model,file) in models.items():


        print(
            "\n======================"
        )

        print(
            "Extracting:",
            name
        )

        print(
            "======================"
        )



        path = os.path.join(
            MODEL_DIR,
            file
        )



        model = load_model(
            model,
            path
        )



        feature_model = FeatureExtractor(
            model,
            name
        )


        feature_model.to(
            DEVICE
        )


        feature_model.eval()



        X,y = extract(
            feature_model,
            loader
        )



        np.save(

            f"{FEATURE_DIR}/{name}_features.npy",

            X

        )


        np.save(

            f"{FEATURE_DIR}/{name}_labels.npy",

            y

        )



        print(
            name,
            "features:",
            X.shape
        )



    print(
        "\nFeature extraction completed!"
    )




if __name__ == "__main__":

    main()