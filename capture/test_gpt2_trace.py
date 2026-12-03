"""Check the GPT-2 adapter against the same uninstrumented upstream model."""

import json
from pathlib import Path
import unittest

import torch

from gpt2_trace import DEFAULT_PROMPT, build_model, byte_ids, capture_forward, export_trace


class GPT2CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_single_forward_captures_real_gpt2_values(self):
        model = build_model(42)
        ids = byte_ids("Hello!")
        calls = []
        handle = model.register_forward_pre_hook(lambda *_: calls.append(True))
        try:
            output, trace = capture_forward(model, ids)
        finally:
            handle.remove()
        self.assertEqual(calls, [True])
        self.assertEqual(len(trace), 26)
        with torch.inference_mode():
            clean = model(input_ids=ids, use_cache=False, output_attentions=True, output_hidden_states=True)
            self.assertTrue(torch.equal(output.logits, clean.logits))
            self.assertTrue(torch.equal(trace["head"].tensor, clean.logits))
            pos = model.transformer.wpe(torch.arange(ids.shape[1]).unsqueeze(0))
            self.assertTrue(torch.equal(trace["pos"].variants["Position"].tensor, pos))
            self.assertTrue(torch.equal(trace["pos"].tensor, clean.hidden_states[0]))
            for i, block in enumerate(model.transformer.h, 1):
                prefix = f"d{i}-"
                normalized = block.ln_1(clean.hidden_states[i - 1])
                expected = block.attn.c_attn(normalized).split(model.config.n_embd, dim=-1)
                for label, projection in zip("QKV", expected):
                    projection = projection.view(1, ids.shape[1], 4, 8).transpose(1, 2)
                    self.assertTrue(torch.equal(trace[prefix + "qkv"].variants[label].tensor, projection))
                self.assertTrue(torch.equal(trace[prefix + "attn"].tensor, clean.attentions[i - 1]))
                self.assertTrue(torch.equal(trace[prefix + "post"].tensor + trace[prefix + "mlp"].tensor,
                                            trace[prefix + "out"].tensor))

    def test_bundled_example_preserves_actual_values_and_sources(self):
        fixture = Path(__file__).resolve().parents[1] / "dist/gpt2-pytorch-example.json"
        reference = json.loads(fixture.read_text(encoding="utf-8"))
        trace = export_trace(DEFAULT_PROMPT, seed=42)
        self.assertEqual(reference["runtime"]["sourceSha256"], trace["runtime"]["sourceSha256"])
        self.assertEqual(reference["tokens"], trace["tokens"])
        self.assertEqual([step["id"] for step in reference["steps"]], [step["id"] for step in trace["steps"]])
        for saved, observed in zip(reference["steps"], trace["steps"]):
            self.assertEqual(saved["capture"], observed["capture"])
            torch.testing.assert_close(torch.tensor(saved["values"]), torch.tensor(observed["values"]),
                                       rtol=2e-5, atol=2e-6)
