from collections.abc import Mapping

import torch

# Present in the released HHA_VCM.pth but absent from the released HHA model (5ce4575 loaded it with
# strict=False): the unused CLIP text encoder (148 tensors, identical to pretrained CLIP ViT-B/16) and
# CLIP's top-level logit_scale. Neither takes part in visual inference.
HHA_TRAINING_ONLY_KEYS = ("logit_scale",)
HHA_TRAINING_ONLY_PREFIXES = ("text_encoder.",)


def load_checkpoint_strict(model, checkpoint_path, device, ignore_unexpected_keys=(), ignore_unexpected_prefixes=()):
    """Load the repository's raw model state dict without accepting partial loads.

    Only *unexpected* checkpoint keys named in ignore_unexpected_keys/prefixes are dropped; a key the model
    defines is never ignored, so missing keys and shape mismatches always fail. Returns the dropped keys.
    """
    try:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=device)
    if not isinstance(state_dict, Mapping):
        raise RuntimeError("Expected a raw model state_dict, not a checkpoint wrapper")

    state_dict = dict(state_dict)
    expected = model.state_dict()
    ignored = sorted(
        key for key in state_dict
        if key not in expected and (key in ignore_unexpected_keys or key.startswith(tuple(ignore_unexpected_prefixes)))
    )
    for key in ignored:
        del state_dict[key]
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
    return ignored
