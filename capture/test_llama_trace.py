"""Run with python -m unittest discover -s capture."""

import json
from pathlib import Path
import sys
import unittest

import torch

from llama_trace import DEFAULT_PROMPT, build_model, byte_ids, capture_forward, export_trace, llama


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_single_instrumented_run_matches_regular_forward(self):
        model, ids = build_model(42), byte_ids("你好")
        calls = []
        trace_before = sys.gettrace()
        handle = model.register_forward_pre_hook(lambda *_: calls.append(True))
        try:
            captured, observations = capture_forward(model, ids)
        finally:
            handle.remove()
        self.assertEqual(calls, [True])
        self.assertIs(sys.gettrace(), trace_before)
        self.assertEqual(len(observations), 36)
        with torch.inference_mode():
            regular = model(input_ids=ids, use_cache=False, output_attentions=True, output_hidden_states=True)
            self.assertTrue(torch.equal(captured.logits, regular.logits))
            self.assertTrue(torch.equal(observations["head"].tensor, regular.logits))
            self.assertTrue(torch.equal(observations["embed"].tensor, regular.hidden_states[0]))
            self.assertTrue(torch.equal(observations["norm"].tensor, regular.hidden_states[-1]))
            positions = torch.arange(ids.shape[1]).unsqueeze(0)
            cos, sin = model.model.rotary_emb(regular.hidden_states[0], positions)
            for index, layer in enumerate(model.model.layers, 1):
                norm = layer.input_layernorm(regular.hidden_states[index - 1])
                self.assertTrue(torch.equal(observations[f"{index}-norm"].tensor, norm))
                q, k, v = [
                    project(norm).reshape(1, ids.shape[1], count, 16).transpose(1, 2)
                    for project, count in [(layer.self_attn.q_proj, 4), (layer.self_attn.k_proj, 2), (layer.self_attn.v_proj, 2)]
                ]
                for label, expected in zip("QKV", (q, k, v)):
                    self.assertTrue(torch.equal(observations[f"{index}-qkv"].variants[label].tensor, expected))
                for label, expected in zip("QK", llama.apply_rotary_pos_emb(q, k, cos, sin)):
                    self.assertTrue(torch.equal(observations[f"{index}-rope"].variants[label].tensor, expected))
                attention = observations[f"{index}-attn"].tensor
                self.assertTrue(torch.equal(attention, regular.attentions[index - 1]))
                self.assertFalse(torch.triu(attention, diagonal=1).any().item())
                post = observations[f"{index}-post"].tensor
                mlp = observations[f"{index}-mlp"].tensor
                self.assertTrue(torch.equal(observations[f"{index}-out"].tensor, post + mlp))

    def test_bundled_fixture_can_be_regenerated(self):
        fixture = Path(__file__).resolve().parents[1] / "dist/llama-pytorch-example.json"
        expected = json.loads(fixture.read_text(encoding="utf-8"))
        current = export_trace(DEFAULT_PROMPT, 42)
        self.assertEqual(expected["inputs"], current["inputs"])
        self.assertEqual(expected["tokens"], current["tokens"])
        self.assertEqual(expected["runtime"]["sourceSha256"], current["runtime"]["sourceSha256"])
        self.assertEqual([x["id"] for x in expected["steps"]], [x["id"] for x in current["steps"]])
        for fixture_step, actual_step in zip(expected["steps"], current["steps"]):
            views = [(fixture_step, actual_step), *zip(fixture_step.get("variants", []), actual_step.get("variants", []))]
            for reference, actual in views:
                self.assertEqual(reference["shape"], actual["shape"])
                self.assertEqual(reference["capture"], actual["capture"])
                torch.testing.assert_close(torch.tensor(reference["values"]), torch.tensor(actual["values"]),
                                           rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
