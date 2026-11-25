from collections.abc import Mapping

import torch


def load_checkpoint_strict(model, checkpoint_path, device):
    """Load the repository's raw model state dict without accepting partial loads."""
    try:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=device)
    if not isinstance(state_dict, Mapping):
        raise RuntimeError("Expected a raw model state_dict, not a checkpoint wrapper")

    expected = model.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    mismatched = [
        "{}: checkpoint {} != model {}".format(key, tuple(state_dict[key].shape), tuple(expected[key].shape))
        for key in sorted(set(expected) & set(state_dict))
        if state_dict[key].shape != expected[key].shape
    ]
    if missing or unexpected or mismatched:
        details = []
        if missing:
            details.append("missing keys: " + ", ".join(missing))
        if unexpected:
            details.append("unexpected keys: " + ", ".join(unexpected))
        if mismatched:
            details.append("shape mismatches: " + "; ".join(mismatched))
        raise RuntimeError("Incompatible checkpoint: " + " | ".join(details))

    model.load_state_dict(state_dict, strict=True)
