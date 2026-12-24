"""Extracted unchanged from state_transfer/runtime/thesis_study/calibrate_probe.py."""
import time

import numpy as np


def fit_pca(features, dimensions):
    import torch
    if features.dtype != np.float32 or features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Invalid calibration feature matrix")
    if type(dimensions) is not int or not 0 < dimensions < min(features.shape):
        raise ValueError("Insufficient independent calibration rows/width")
    started = time.perf_counter()
    data = torch.from_numpy(features).double()
    mean = data.mean(0).float()
    centered = data - mean.double()
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    threshold = torch.finfo(torch.float64).eps * max(features.shape) * singular[0]
    if not bool(singular[dimensions - 1] > threshold):
        raise ValueError("Calibration numerical rank is below requested dimensions")
    components = vh[:dimensions].float()
    pivot = components.abs().argmax(1)
    components *= torch.sign(components[torch.arange(dimensions), pivot])[:, None]
    variance = singular.square()
    stats = {"method": "Exact torch.linalg.svd CPU float64; float32 stored mean/components",
        "rows": features.shape[0], "width": features.shape[1], "dimensions": dimensions,
        "seconds": time.perf_counter() - started, "singular_values": singular.tolist(),
        "cumulative_explained_variance": (variance.cumsum(0) / variance.sum()).tolist(),
        "sign_rule": "Largest absolute loading is positive", "generation_performed": False}
    return mean.numpy().copy(), components.numpy().copy(), stats
