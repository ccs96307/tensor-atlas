import json
from pathlib import Path
import unittest

import torch
import transformers

if transformers.__version__ != "5.25.1":
    raise unittest.SkipTest("ViT capture uses Transformers 5.25.1.")

from vit_trace import export, model_for, pixel_tensor, read_image, record


class ViTCaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_capture_matches_uninstrumented_classifier(self):
        pixels = pixel_tensor(read_image())
        model = model_for(42)
        observations, measured = record(model, pixels)
        with torch.inference_mode():
            control = model(pixel_values=pixels, output_attentions=True)
        torch.testing.assert_close(measured.logits, control.logits, rtol=0, atol=0)
        steps = {step["id"]: step for step in observations}
        self.assertEqual(len(steps), 42)
        for layer, attention in enumerate(control.attentions, 1):
            observed = steps[f"v{layer}-attn"]
            self.assertEqual(observed["shape"], [1, 4, 17, 17])
            self.assertFalse(observed["truncated"])
            torch.testing.assert_close(torch.tensor([head["values"] for head in observed["variants"]]), attention[0])
        actual = torch.tensor(steps["classification"]["values"])
        torch.testing.assert_close(actual, control.logits, rtol=0, atol=0)

    def test_fixture_matches_export(self):
        path = Path(__file__).resolve().parents[1] / "dist/vit-pytorch-example.json"
        fixture = json.loads(path.read_text())
        trace = export(fixture["runtime"]["seed"])
        self.assertEqual(fixture["inputs"], trace["inputs"])
        self.assertEqual(fixture["steps"], trace["steps"])
        self.assertEqual(fixture["output"], trace["output"])


if __name__ == "__main__":
    unittest.main()
