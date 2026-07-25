
import os
import sys
import torch
from torchvision import transforms
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np

# Add project root to path
sys.path.append("/content/drive/MyDrive/SkinAI_Project")

from src.data.dataset import SkinDataset
from src.models.cnn import CNN
from src.models.resnet50 import ResNet50
from src.models.efficientnet import EfficientNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)


# Paths
TEST_CSV = "data/processed/test.csv"
IMAGE_DIR = "data/raw/HAM10000/images"

MODEL_DIR = "models"
RESULT_DIR = "results"

os.makedirs(RESULT_DIR, exist_ok=True)


# Classes
classes = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]


# Dataset
test_transform = transforms.Compose([     transforms.Resize((224,224)),     transforms.ToTensor(),     transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) ]) 
test_dataset = SkinDataset(
    csv_file=TEST_CSV,
    image_dir=IMAGE_DIR,
    transform=test_transform
)


test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


print("Test samples:", len(test_dataset))


def evaluate_model(model, model_name, weight_file):

    print("\n==============================")
    print("Evaluating:", model_name)
    print("==============================")

    model.load_state_dict(
        torch.load(
            os.path.join(MODEL_DIR, weight_file),
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()


    predictions = []
    actual = []


    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual.extend(
                labels.cpu().numpy()
            )


    acc = accuracy_score(actual, predictions)

    print(
        f"{model_name} Accuracy: {acc*100:.2f}%"
    )


    report = classification_report(
        actual,
        predictions,
        target_names=classes
    )


    print(report)


    # Save report
    with open(
        f"{RESULT_DIR}/{model_name}_report.txt",
        "w"
    ) as f:
        f.write(report)


    # Save confusion matrix
    cm = confusion_matrix(
        actual,
        predictions
    )

    np.savetxt(
        f"{RESULT_DIR}/{model_name}_confusion_matrix.csv",
        cm,
        fmt="%d"
    )



# Evaluate CNN
cnn = CNN(num_classes=7)

evaluate_model(
    cnn,
    "CNN",
    "best_cnn.pth"
)


# Evaluate ResNet50
resnet = ResNet50(num_classes=7)

evaluate_model(
    resnet,
    "ResNet50",
    "best_resnet50.pth"
)


# Evaluate EfficientNet
efficient = EfficientNet(num_classes=7)

evaluate_model(
    efficient,
    "EfficientNet",
    "best_efficientnet.pth"
)


print("\nEvaluation completed successfully!")
