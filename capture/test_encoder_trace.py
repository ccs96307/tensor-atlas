"""Check the recorded encoder and encoder–decoder tensors against upstream outputs."""

import unittest

import torch

from encoder_trace import build, capture_bert, capture_t5, input_ids


class EncoderCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_bert_capture_preserves_bidirectional_attention(self):
        model = build("bert", 42)
        ids = input_ids("你好", before=(259,), after=(260,))
        output, trace = capture_bert(model, ids)
        with torch.inference_mode():
            clean = model(input_ids=ids, output_attentions=True, output_hidden_states=True)
        torch.testing.assert_close(trace["hidden"].tensor, clean.last_hidden_state, rtol=0, atol=0)
        torch.testing.assert_close(output.last_hidden_state, clean.last_hidden_state, rtol=0, atol=0)
        for index, attn in enumerate(clean.attentions, 1):
            captured = trace[f"e{index}-attn"]
            self.assertFalse(captured.causal)
            self.assertGreater(captured.tensor[0, 0, 0, 1].item(), 0)
            torch.testing.assert_close(captured.tensor, attn, rtol=0, atol=0)

    def test_t5_capture_preserves_rectangular_cross_attention_and_shared_bias(self):
        model = build("t5", 42)
        source = input_ids("Five", after=(1,))
        target = input_ids("Hi", before=(2,))
        output, trace = capture_t5(model, source, target)
        with torch.inference_mode():
            clean = model(input_ids=source, decoder_input_ids=target, use_cache=False,
                          output_attentions=True, output_hidden_states=True)
        torch.testing.assert_close(output.logits, clean.logits, rtol=0, atol=0)
        torch.testing.assert_close(trace["memory"].tensor, clean.encoder_last_hidden_state, rtol=0, atol=0)
        for i in range(1, 3):
            cross = trace[f"d{i}-cross-attn"]
            self.assertFalse(cross.causal)
            self.assertEqual(tuple(cross.tensor.shape), (1, 4, 3, 5))
            torch.testing.assert_close(cross.tensor, clean.cross_attentions[i - 1], rtol=0, atol=0)
            causal = trace[f"d{i}-attn"]
            self.assertTrue(causal.causal)
            self.assertFalse(torch.triu(causal.tensor, diagonal=1).any().item())
        self.assertEqual(trace["d1-bias"].tensor.data_ptr(), trace["d2-bias"].tensor.data_ptr())
        torch.testing.assert_close(trace["d1-bias"].tensor, trace["d2-bias"].tensor, rtol=0, atol=0)
