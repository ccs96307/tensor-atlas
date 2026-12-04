import json
from pathlib import Path
import unittest

import torch
import transformers

if transformers.__version__ != "5.25.1":
    raise unittest.SkipTest("Gemma 3 capture uses Transformers 5.25.1.")

from gemma3_trace import arguments_for, export, model_for, record
from image_inputs import read_image


class Gemma3CaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_captured_fusion_and_attention_match_upstream(self):
        rgb = read_image()
        arguments = arguments_for(rgb, "image")
        model = model_for(42, 2)
        steps, measured = record(model, arguments)
        with torch.inference_mode():
            control = model(**arguments, output_attentions=True)
            vision = model.model.vision_tower(pixel_values=arguments["pixel_values"], output_attentions=True)
            changed = model(**arguments_for(bytes(len(rgb)), "image"))

        torch.testing.assert_close(measured.logits, control.logits, rtol=0, atol=0)
        self.assertFalse(torch.allclose(control.logits[:, -1], changed.logits[:, -1]))
        self.assertEqual(len(steps), 60)
        observed = {step["id"]: step for step in steps}
        features = vision.last_hidden_state.reshape(4, 4, 24)
        pooled = features.reshape(2, 2, 2, 2, 24).mean(dim=(1, 3)).reshape(4, 24)
        torch.testing.assert_close(torch.tensor(observed["vision-pool"]["values"]), pooled[:, :16])
        projected = torch.tensor(observed["project"]["values"])
        torch.testing.assert_close(projected, control.image_outputs.pooler_output[0, :, :16], rtol=0, atol=0)
        torch.testing.assert_close(torch.tensor(observed["fusion"]["values"][1:5]), projected, rtol=0, atol=0)
        expected_blocks = [-1, 0, 0, 0, 0] + [-1] * 5
        self.assertEqual(observed["image-block"]["values"], [expected_blocks])

        for layer, baseline in enumerate(vision.attentions, 1):
            head_views = observed[f"v{layer}-attn"]["variants"]
            torch.testing.assert_close(torch.tensor([head["values"] for head in head_views]), baseline[0], rtol=0, atol=0)
        for layer, baseline in enumerate(control.attentions, 1):
            head_views = observed[f"d{layer}-attn"]["variants"]
            torch.testing.assert_close(torch.tensor([head["values"] for head in head_views]), baseline[0], rtol=0, atol=0)
            mask = observed[f"d{layer}-mask"]["values"]
            self.assertEqual(mask[1][4], 0)
            self.assertLess(mask[1][5], 0)
            self.assertEqual(mask[7][1] == 0, layer == 6)

    def test_reproducible_bundled_fixture(self):
        path = Path(__file__).resolve().parents[1] / "dist/gemma3-pytorch-example.json"
        expected = json.loads(path.read_text())
        self.assertEqual(expected, export(expected["inputs"]["source"], expected["runtime"]["seed"],
                                          expected["inputs"]["slidingWindow"]))


if __name__ == "__main__":
    unittest.main()
