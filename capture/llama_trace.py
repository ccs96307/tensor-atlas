"""Record one forward pass through the pinned Hugging Face Llama source."""

from contextlib import ExitStack
import inspect
import sys

import torch
from transformers.models.llama import modeling_llama as llama

from trace_support import CONTEXT, Observation, byte_ids, capture_cli, check_runtime, make_snapshot, source_line

SOURCE_SHA256 = "4b18e2aec9f94e1545a9abc5cdbd11cf3834b9df68402d16cb69415cc5fd4c50"
DEFAULT_PROMPT = "Hello, Llama!"


def build_model(seed):
    check_runtime(llama, SOURCE_SHA256)
    config = llama.LlamaConfig(
        vocab_size=259,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=CONTEXT,
        rms_norm_eps=1e-5,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return llama.LlamaForCausalLM(config).eval()


def capture_forward(model, input_ids):
    """Read the exact tensors produced by one call, including Python attention locals."""
    attention_forward = inspect.unwrap(llama.LlamaAttention.forward)
    first_projection = source_line(attention_forward, "query_states = self.q_proj")
    projected = source_line(attention_forward, "cos, sin = position_embeddings")
    rotate = source_line(attention_forward, "query_states, key_states = apply_rotary_pos_emb")
    rotated = source_line(attention_forward, "if past_key_value is not None:")
    attention_weights = source_line(llama.eager_attention_forward, "attn_weights = nn.functional.softmax")
    observations = {"tokens": Observation(input_ids, None, "tokens")}

    def record_op(key, tensor, line, view="sequence"):
        observations[key] = Observation(tensor.detach(), line, view)

    def trace_attention(frame, event, _arg):
        if event != "line" or frame.f_lineno not in (projected, rotated):
            return trace_attention
        local = frame.f_locals
        layer = str(local["self"].layer_idx + 1)
        if frame.f_lineno == projected:
            kind = "qkv"
            tensors = {"Q": ("query_states", first_projection), "K": ("key_states", first_projection + 1),
                       "V": ("value_states", first_projection + 2)}
        else:
            kind = "rope"
            tensors = {"Q": ("query_states", rotate), "K": ("key_states", rotate)}
        variants = {label: Observation(local[name].detach(), line, "heads")
                    for label, (name, line) in tensors.items()}
        first = variants["Q"]
        observations[f"{layer}-{kind}"] = Observation(first.tensor, first.line, first.view, variants)
        return trace_attention

    def trace_calls(frame, event, _arg):
        if event == "call" and frame.f_code is attention_forward.__code__:
            return trace_attention
        return None

    with ExitStack() as cleanup:
        def observe(module, fn):
            cleanup.callback(module.register_forward_hook(fn).remove)

        def observe_output(module, key, line):
            def hook(_module, _args, output):
                record_op(key, output, line)
            observe(module, hook)

        def observe_layer(layer, index):
            decoder = llama.LlamaDecoderLayer.forward
            observe_output(layer.input_layernorm, f"{index}-norm",
                           source_line(decoder, "hidden_states = self.input_layernorm"))
            # The argument passed to the second norm is the completed attention residual.
            post_norm = source_line(decoder, "hidden_states = self.post_attention_layernorm")
            def post_residual(_module, args):
                record_op(f"{index}-post", args[0], post_norm - 4)
            cleanup.callback(layer.post_attention_layernorm.register_forward_pre_hook(post_residual).remove)
            observe_output(layer.post_attention_layernorm, f"{index}-ffnorm", post_norm)
            observe_output(layer.mlp, f"{index}-mlp", source_line(llama.LlamaMLP.forward, "down_proj ="))
            def attention_hook(_module, _args, output):
                weights = output[1].detach()
                heads = {f"H{i + 1}": Observation(weights[0, i], attention_weights, "attention")
                         for i in range(weights.shape[1])}
                observations[f"{index}-attn"] = Observation(weights, attention_weights, "attention", heads)
            observe(layer.self_attn, attention_hook)

            # The layer's returned tensor is the result of its second residual addition.
            def layer_hook(_module, _args, output):
                record_op(f"{index}-out", output[0], post_norm + 2)
            observe(layer, layer_hook)

        observe_output(model.model.embed_tokens, "embed", source_line(llama.LlamaModel.forward, "inputs_embeds = self.embed_tokens"))
        for index, layer in enumerate(model.model.layers, 1):
            observe_layer(layer, index)
        observe_output(model.model.norm, "norm", source_line(llama.LlamaModel.forward, "hidden_states = self.norm"))
        observe_output(model.lm_head, "head", source_line(llama.LlamaForCausalLM.forward, "logits = self.lm_head"))
        previous_trace = sys.gettrace()
        cleanup.callback(sys.settrace, previous_trace)
        sys.settrace(trace_calls)
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=False, output_attentions=True, output_hidden_states=True)

    if len(observations) != 4 + 8 * model.config.num_hidden_layers:
        raise RuntimeError("The forward pass did not produce all expected observations.")
    return output, observations


def export_trace(prompt, seed):
    ids = byte_ids(prompt)
    output, observations = capture_forward(build_model(seed), ids)

    def group(key):
        if "-" in key:
            return int(key.partition("-")[0])
        return "input" if key in ("tokens", "embed") else "output"

    return make_snapshot("llama", "Llama", SOURCE_SHA256, prompt, seed, ids, output, observations, group)


if __name__ == "__main__":
    capture_cli(__doc__, DEFAULT_PROMPT, export_trace)
