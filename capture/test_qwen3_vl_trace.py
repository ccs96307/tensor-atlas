import json
from pathlib import Path
import unittest

import torch
import transformers

if transformers.__version__ != "5.25.1":
    raise unittest.SkipTest("Qwen3-VL capture uses Transformers 5.25.1.")

from image_inputs import pixel_tensor, read_image
from qwen3_vl_trace import arguments_for, export, model_for, record


class Qwen3VlCaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_captured_deepstack_and_logits_match_upstream(self):
        rgb = read_image()
        arguments = arguments_for(rgb, "看圖")
        model = model_for(42)
        steps, measured = record(model, arguments)
        with torch.inference_mode():
            control = model(**arguments, output_attentions=True)
            different_image = model(**arguments_for(bytes(len(rgb)), "看圖"))
        torch.testing.assert_close(measured.logits, control.logits, rtol=0, atol=0)
        self.assertFalse(torch.allclose(control.logits[:, -1], different_image.logits[:, -1]))
        self.assertEqual(len(steps), 40)

        observed = {step["id"]: step for step in steps}
        for index, heads in enumerate(control.attentions, 1):
            actual = torch.tensor([head["values"] for head in observed[f"d{index}-attn"]["variants"]])
            torch.testing.assert_close(actual, heads[0], rtol=0, atol=0)
        for index, feature in enumerate(control.image_outputs.deepstack_features, 1):
            step = observed[f"d{index}-inject"]
            after, before, addend = [torch.tensor(view["values"]) for view in step["variants"]]
            torch.testing.assert_close(addend, feature[0][:, :16], rtol=0, atol=0)
            expected = before.clone()
            expected[1:5] += addend
            torch.testing.assert_close(after, expected, rtol=0, atol=0)
        self.assertEqual([axis[:6] for axis in observed["mrope"]["values"]],
                         [[0, 1, 1, 1, 1, 3], [0, 1, 1, 2, 2, 3], [0, 1, 2, 1, 2, 3]])

    def test_packed_input_matches_spatial_neighbors_and_repeats_still_frame(self):
        rgb = read_image()
        image = pixel_tensor(rgb)[0]
        packed = arguments_for(rgb, "")["pixel_values"].view(16, 3, 2, 4, 4)
        for i, patch in enumerate(packed):
            group, offset = divmod(i, 4)
            y = ((group // 2) * 2 + offset // 2) * 4
            x = ((group % 2) * 2 + offset % 2) * 4
            torch.testing.assert_close(patch[:, 0], image[:, y:y + 4, x:x + 4], rtol=0, atol=0)
            torch.testing.assert_close(patch[:, 1], patch[:, 0], rtol=0, atol=0)

    def test_fixture_is_reproducible(self):
        path = Path(__file__).resolve().parents[1] / "dist/qwen3_vl-pytorch-example.json"
        fixture = json.loads(path.read_text())
        self.assertEqual(fixture, export(fixture["inputs"]["source"], fixture["runtime"]["seed"]))


if __name__ == "__main__":
    unittest.main()
