import torch
import os

def select_device(requested):
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return torch.device("cpu")
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return torch.device("cpu")

def describe(device: torch._C.device):
    return device.type