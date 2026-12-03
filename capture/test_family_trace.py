"""Compare captured tensors with ordinary upstream forwards."""

import unittest

import torch

from family_trace import MODELS, build, byte_ids, capture_forward


class FamilyCaptureTests(unittest.TestCase):
    def test_each_capture_preserves_forward_results(self):
        torch.set_num_threads(1)
        ids = byte_ids("你好")
        for model_id in MODELS:
            with self.subTest(model=model_id), torch.inference_mode():
                model = build(model_id, 42)
                output, trace = capture_forward(model_id, model, ids)
                clean = model(input_ids=ids, use_cache=False, output_attentions=True, output_hidden_states=True)
                torch.testing.assert_close(output.logits, clean.logits, rtol=0, atol=0)
                torch.testing.assert_close(trace["d1-attn"].tensor, clean.attentions[0], rtol=0, atol=0)
                self.assertTrue(torch.isfinite(trace["head"].tensor).all())
                torch.testing.assert_close(trace["d2-post"].tensor + trace["d2-mlp"].tensor, trace["d2-out"].tensor)
                if model_id == "kimi_k2":
                    route = trace["d2-router"].variants
                    self.assertEqual(route["Expert IDs"].tensor.shape, (ids.shape[1], 2))
                    torch.testing.assert_close(route["Scaled weights"].tensor.sum(dim=1),
                                               torch.full((ids.shape[1],), 2.827))
                    self.assertIn("d2-shared", trace)
                elif model_id == "mixtral":
                    for i in range(1, 4):
                        router = trace[f"d{i}-router"]
                        expected = router.tensor.topk(2, dim=-1).indices.tolist()
                        self.assertEqual([[route["id"] for route in row] for row in router.routes], expected)
                        for row in router.routes:
                            self.assertAlmostEqual(sum(route["weight"] for route in row), 1, delta=1e-6)
                else:
                    self.assertEqual(trace["d1-qkv"].variants["K"].tensor.shape, (1, 2, ids.shape[1], 8))
                    self.assertIn("d1-rope", trace)
