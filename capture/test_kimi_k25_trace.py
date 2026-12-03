import json
from pathlib import Path
import unittest

import torch
import transformers

if transformers.__version__ != "5.25.1":
    raise unittest.SkipTest("Kimi K2.5 capture uses Transformers 5.25.1.")

from kimi_k25_trace import export, input_image, inputs_for, model_for, record


class KimiK25CaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_capture_preserves_upstream_logits(self):
        arguments = inputs_for(input_image(None), "圖")
        model = model_for(17)
        steps, measured = record(model, arguments)
        with torch.inference_mode():
            control = model(**arguments)
        torch.testing.assert_close(measured.logits, control.logits, rtol=0, atol=0)
        self.assertEqual(len(steps), 25)

    def test_bundled_fixture_matches_capture(self):
        fixture = Path(__file__).resolve().parents[1] / "dist/kimi_k25-pytorch-example.json"
        expected = json.loads(fixture.read_text())
        actual = export(expected["inputs"]["source"], expected["runtime"]["seed"])
        for saved, observed in zip(expected["steps"], actual["steps"], strict=True):
            torch.testing.assert_close(torch.tensor(saved["values"]), torch.tensor(observed["values"]))
            self.assertEqual(saved["capture"], observed["capture"])
            self.assertEqual(saved["shape"], observed["shape"])


if __name__ == "__main__":
    unittest.main()
