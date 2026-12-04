import json
from pathlib import Path
import unittest

import torch
import transformers

if transformers.__version__ != "5.25.1":
    raise unittest.SkipTest("Mistral capture uses Transformers 5.25.1.")

from mistral_trace import export, model_for, record
from trace_support import byte_ids


class MistralCaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_mask_and_heads_match_upstream_forward(self):
        ids = byte_ids("0123456789")
        model = model_for(42, 4)
        steps, captured = record(model, ids)
        with torch.inference_mode():
            baseline = model(input_ids=ids, use_cache=False, output_attentions=True)

        torch.testing.assert_close(captured.logits, baseline.logits, rtol=0, atol=0)
        positions = torch.arange(ids.shape[1])
        offset = positions[:, None] - positions[None, :]
        allowed = (offset >= 0) & (offset < 4)
        observations = {step["id"]: step for step in steps}
        self.assertEqual(len(steps), 34)
        for layer, weights in enumerate(baseline.attentions, 1):
            raw = torch.tensor(observations[f"d{layer}-mask"]["values"])
            self.assertEqual(raw[6, 2].item(), torch.finfo(torch.float32).min)
            self.assertEqual(raw[6, 3].item(), 0)
            self.assertEqual(raw[6, 7].item(), torch.finfo(torch.float32).min)
            torch.testing.assert_close(raw == 0, allowed)
            observed = torch.tensor([view["values"] for view in observations[f"d{layer}-attn"]["variants"]])
            torch.testing.assert_close(observed, weights[0], rtol=0, atol=0)

    def test_mask_window_limits(self):
        for window, expected in ((1, [[0], [1], [2]]), (40, [[0], [0, 1], [0, 1, 2]])):
            with self.subTest(window=window):
                result = export("xy", window=window)
                rows = next(step["values"] for step in result["steps"] if step["id"] == "d3-mask")
                self.assertEqual([[i for i, value in enumerate(row) if value == 0] for row in rows], expected)

    def test_bundled_trace_is_reproducible(self):
        fixture = Path(__file__).resolve().parents[1] / "dist/mistral-pytorch-example.json"
        sample = json.loads(fixture.read_text())
        actual = export(sample["inputs"]["source"], sample["runtime"]["seed"], sample["inputs"]["slidingWindow"])
        self.assertEqual(actual, sample)


if __name__ == "__main__":
    unittest.main()
