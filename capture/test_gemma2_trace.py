import json
from pathlib import Path
import unittest

import torch
import transformers

if transformers.__version__ != "5.25.1":
    raise unittest.SkipTest("Gemma 2 capture uses Transformers 5.25.1.")

from gemma2_trace import export, model_for, record
from trace_support import byte_ids


class Gemma2CaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_captured_local_and_global_layers_match_upstream(self):
        ids = byte_ids("0123456789")
        model = model_for(42, 4)
        steps, captured = record(model, ids)
        with torch.inference_mode():
            control = model(input_ids=ids, use_cache=False, output_attentions=True)

        torch.testing.assert_close(captured.logits, control.logits, rtol=0, atol=0)
        observed = {step["id"]: step for step in steps}
        self.assertEqual(len(steps), 57)
        self.assertEqual(model.config.layer_types, ["sliding_attention", "full_attention"] * 2)
        delta = torch.arange(ids.shape[1])[:, None] - torch.arange(ids.shape[1])[None, :]
        for layer, (kind, control_heads) in enumerate(zip(model.config.layer_types, control.attentions, strict=True), 1):
            mask = torch.tensor(observed[f"d{layer}-mask"]["values"])
            expected = (delta >= 0) & ((delta < 4) if kind == "sliding_attention" else True)
            torch.testing.assert_close(mask == 0, expected)
            scores = torch.tensor([view["values"] for view in observed[f"d{layer}-softcap"]["variants"]])
            weights = torch.tensor([view["values"] for view in observed[f"d{layer}-attn"]["variants"]])
            torch.testing.assert_close(weights, control_heads[0], rtol=0, atol=0)
            torch.testing.assert_close((scores + mask).softmax(dim=-1), weights, rtol=0, atol=0)
            self.assertEqual(weights[0, 7, 8].item(), 0)
            self.assertEqual(weights[0, 7, 0].item() > 0, kind == "full_attention")

    def test_reproducible_bundled_fixture(self):
        fixture = Path(__file__).resolve().parents[1] / "dist/gemma2-pytorch-example.json"
        data = json.loads(fixture.read_text())
        self.assertEqual(data, export(data["inputs"]["source"], data["runtime"]["seed"], data["inputs"]["slidingWindow"]))


if __name__ == "__main__":
    unittest.main()
