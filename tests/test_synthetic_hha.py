from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch
import torch.nn as nn

import network.model as hha_model
from network.clip.model import VisionTransformer


class _RandomClip(nn.Module):
    def __init__(self):
        super().__init__()
        # Shape-compatible ViT-B/16, intentionally random: no CLIP artifact is downloaded.
        self.visual = VisionTransformer(18, 9, 16, 16, 768, 12, 12, 512)


class SyntheticHHAForwardTests(unittest.TestCase):
    def test_actual_hha_diagnostics_and_retrieval_parity(self):
        config = SimpleNamespace(sequence_length=6)
        with patch.object(hha_model, "load_clip_to_cpu", return_value=(_RandomClip(), {})):
            model = hha_model.Model(config, num_classes=2, img_h=288, img_w=144).eval()

        hyperbolic_outputs = []
        cross_attention_inputs = []
        hyper_hook = model.hyp_image_encoder.resblocks[0].register_forward_hook(
            lambda _module, _inputs, output: hyperbolic_outputs.append(output.detach())
        )
        cross_hook = model.cross_attn.register_forward_pre_hook(
            lambda _module, inputs: cross_attention_inputs.append(inputs[1].detach())
        )
        inputs = torch.randn(6, 3, 288, 144)
        with torch.no_grad():
            baseline = model(x1=inputs)
            diagnostics = model.extract_diagnostics(inputs)
        hyper_hook.remove()
        cross_hook.remove()

        self.assertEqual(tuple(baseline.shape), (1, 1536))
        self.assertTrue(torch.equal(baseline, diagnostics["retrieval_embedding"]))
        self.assertEqual(tuple(diagnostics["frame_cls"].shape), (1, 6, 768))
        self.assertEqual(tuple(diagnostics["hyperbolic_temporal"].shape), (1, 6, 768))
        self.assertEqual(tuple(diagnostics["hierarchical_memory"].shape), (1, 6, 6, 768))
        # Six HGI invocations occur per forward; the final hook output is the stored HGI representation.
        self.assertTrue(torch.equal(diagnostics["hyperbolic_temporal"], hyperbolic_outputs[-1]))
        # DGF consumes exactly the flattened memory exported by diagnostics.
        self.assertTrue(torch.equal(cross_attention_inputs[-1], diagnostics["hierarchical_memory"].reshape(1, 36, 768)))


if __name__ == "__main__":
    unittest.main()
