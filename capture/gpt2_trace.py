"""Record one forward pass through the pinned Hugging Face GPT-2 source."""

from contextlib import ExitStack
import inspect
import sys

import torch
from transformers.models.gpt2 import modeling_gpt2 as gpt2

from trace_support import CONTEXT, Observation, byte_ids, capture_cli, check_runtime, make_snapshot, source_line

SOURCE_SHA256 = "776a278b5bf1b67acbef97ca1011f1823b11315cf6827d1501df5f48de827a18"
DEFAULT_PROMPT = "Hello, GPT-2!"


def build_model(seed):
    check_runtime(gpt2, SOURCE_SHA256)
    config = gpt2.GPT2Config(
        vocab_size=259, n_positions=CONTEXT, n_embd=32, n_layer=3, n_head=4, n_inner=64,
        bos_token_id=0, eos_token_id=1, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return gpt2.GPT2LMHeadModel(config).eval()


def capture_forward(model, input_ids):
    attention_forward = inspect.unwrap(gpt2.GPT2Attention.forward)
    projection_line = source_line(attention_forward, "query_states, key_states, value_states = self.c_attn")
    projected_line = source_line(attention_forward, "if past_key_value is not None:")
    attention_line = source_line(gpt2.eager_attention_forward, "attn_weights = nn.functional.softmax")
    model_forward = inspect.unwrap(gpt2.GPT2Model.forward)
    position_line = source_line(model_forward, "position_embeds = self.wpe")
    combined_line = source_line(model_forward, "hidden_states = inputs_embeds + position_embeds")
    observations = {"tokens": Observation(input_ids, None, "tokens")}

    def record(key, tensor, line):
        observations[key] = Observation(tensor.detach(), line)

    def trace_attention(frame, event, _arg):
        if event == "line" and frame.f_lineno == projected_line:
            variables = frame.f_locals
            index = variables["self"].layer_idx + 1
            variants = {
                label: Observation(variables[name].detach(), projection_line, "heads")
                for label, name in (("Q", "query_states"), ("K", "key_states"), ("V", "value_states"))
            }
            observations[f"d{index}-qkv"] = Observation(variants["Q"].tensor, projection_line, "heads", variants)
        return trace_attention

    def trace_calls(frame, event, _arg):
        if event == "call" and frame.f_code is attention_forward.__code__:
            return trace_attention
        return None

    with ExitStack() as cleanup:
        def observe(module, callback):
            cleanup.callback(module.register_forward_hook(callback).remove)

        def observe_output(module, key, line, first=False):
            def hook(_module, _args, output):
                record(key, output[0] if first else output, line)
            observe(module, hook)

        observed_position = None

        def position_hook(_module, _args, output):
            nonlocal observed_position
            observed_position = Observation(output.detach(), position_line)

        def combined_hook(_module, args):
            combined = Observation(args[0].detach(), combined_line)
            variants = {"Combined": combined, "Position": observed_position}
            observations["pos"] = Observation(combined.tensor, combined_line, variants=variants)

        observe_output(model.transformer.wte, "embed", source_line(model_forward, "inputs_embeds = self.wte"))
        observe(model.transformer.wpe, position_hook)
        cleanup.callback(model.transformer.drop.register_forward_pre_hook(combined_hook).remove)

        def observe_block(block, index):
            key = f"d{index}-"
            block_forward = gpt2.GPT2Block.forward
            observe_output(block.ln_1, key + "norm", source_line(block_forward, "hidden_states = self.ln_1"))
            residual_line = source_line(block_forward, "hidden_states = attn_output + residual")
            cleanup.callback(block.ln_2.register_forward_pre_hook(
                lambda _module, args: record(key + "post", args[0], residual_line)).remove)
            observe_output(block.ln_2, key + "ffnorm", source_line(block_forward, "hidden_states = self.ln_2"))
            observe_output(block.mlp, key + "mlp", source_line(block_forward, "feed_forward_hidden_states = self.mlp"))
            observe_output(block, key + "out", source_line(block_forward, "hidden_states = residual + feed_forward_hidden_states"), first=True)

            def attention_hook(_module, _args, output):
                weights = output[1].detach()
                heads = {f"H{i + 1}": Observation(weights[0, i], attention_line, "attention")
                         for i in range(weights.shape[1])}
                observations[key + "attn"] = Observation(weights, attention_line, "attention", heads)

            observe(block.attn, attention_hook)

        for index, block in enumerate(model.transformer.h, 1):
            observe_block(block, index)
        observe_output(model.transformer.ln_f, "norm", source_line(model_forward, "hidden_states = self.ln_f"))
        observe_output(model.lm_head, "head", source_line(gpt2.GPT2LMHeadModel.forward, "logits = self.lm_head"))
        cleanup.callback(sys.settrace, sys.gettrace())
        sys.settrace(trace_calls)
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=False, output_attentions=True, output_hidden_states=True)

    if len(observations) != 5 + 7 * model.config.n_layer:
        raise RuntimeError("The GPT-2 forward pass did not produce all expected observations.")
    return output, observations


def export_trace(prompt, seed):
    ids = byte_ids(prompt)
    output, observations = capture_forward(build_model(seed), ids)

    def group(key):
        if "-" in key:
            return key.partition("-")[0]
        return "input" if key in ("tokens", "embed", "pos") else "output"

    return make_snapshot("gpt2", "GPT-2", SOURCE_SHA256, prompt, seed, ids, output, observations, group)


if __name__ == "__main__":
    capture_cli(__doc__, DEFAULT_PROMPT, export_trace)
