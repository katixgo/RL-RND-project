import hashlib
import os
import random

import numpy as np
import torch


def choose_device(name):
    mps = torch.backends.mps.is_available()
    cuda = torch.cuda.is_available()
    device = ("cuda" if cuda else "mps" if mps else "cpu") if name == "auto" else name
    if (device == "mps" and not mps) or (device == "cuda" and not cuda):
        raise RuntimeError(f"Explicit device '{device}' is unavailable in this PyTorch installation")
    return torch.device(device)


def seed_everything(seed, cpu_threads, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False


def derived_seed(seed, namespace, segment=0, stream=0):
    return int(np.random.SeedSequence([seed, namespace, segment, stream]).generate_state(1)[0])


def fingerprint(module, *, trainable_only=False):
    digest = hashlib.sha256()
    tensors = module.named_parameters() if trainable_only else module.state_dict().items()
    for key, tensor in tensors:
        if not trainable_only or tensor.requires_grad:
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
