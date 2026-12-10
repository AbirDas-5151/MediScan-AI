"""Load the trained MediScan model.

The weights live on the Hugging Face Hub instead of in git:
https://huggingface.co/Abir9/mediscan-resnet50-ham10000
A local file is used instead if it exists (e.g. after training yourself).
"""
import os

import torch

from models.train_model import create_model
from utils.classes import NUM_CLASSES

HF_REPO_ID = "Abir9/mediscan-resnet50-ham10000"
HF_FILENAME = "resnet50_medical.pth"
LOCAL_WEIGHTS = os.environ.get("MEDISCAN_WEIGHTS", "weights/resnet50_medical.pth")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def weights_path():
    if os.path.exists(LOCAL_WEIGHTS):
        return LOCAL_WEIGHTS
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)


def load_trained_model(device=None):
    device = device or get_device()
    model = create_model(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(weights_path(), map_location="cpu"))
    model.to(device)
    model.eval()
    return model
