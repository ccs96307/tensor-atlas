"""Capture real, small upstream forwards for Qwen3, Kimi K2 text, GLM-4, and Mixtral."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import torch
from transformers.models.qwen2 import modeling_qwen2 as qwen2
from transformers.models.qwen3 import modeling_qwen3 as qwen
from transformers.models.deepseek_v3 import modeling_deepseek_v3 as deepseek
from transformers.models.glm import modeling_glm as glm
from transformers.models.mixtral import modeling_mixtral as mixtral

from trace_support import CONTEXT, Observation, byte_ids, check_runtime, make_snapshot

MODELS = {
    "qwen2": ("Qwen2 / 2.5 text", qwen2, qwen2.Qwen2Config, qwen2.Qwen2ForCausalLM,
              "35847fd8ee493d79fefd799d1bb4e8b634633ead0d22df338ed70cdb5329b834",
              {"num_key_value_heads": 2}, (386, 233, 116, 247, 251, 252, 253, 449, 560)),
    "qwen3": ("Qwen3", qwen, qwen.Qwen3Config, qwen.Qwen3ForCausalLM,
              "c12b4c4a34a06e887f3df399b1b09e9966c12d2a19769c258b7379066e585ea4",
              {"num_key_value_heads": 2, "head_dim": 8}, (412, 259, 152, 273, 277, 278, 279, 475, 586)),
    "kimi_k2": ("Kimi K2 text", deepseek, deepseek.DeepseekV3Config, deepseek.DeepseekV3ForCausalLM,
                "26d54f3e08161c5ac1e5f842812360b1efea927bf5b0a57b27b9e065dcde0a63",
                {"num_key_value_heads": 4, "n_shared_experts": 1, "n_routed_experts": 4,
                 "moe_intermediate_size": 16, "q_lora_rank": 12, "kv_lora_rank": 8,
                 "qk_rope_head_dim": 4, "qk_nope_head_dim": 4, "v_head_dim": 8,
                 "n_group": 1, "topk_group": 1, "num_experts_per_tok": 2,
                 "first_k_dense_replace": 1, "routed_scaling_factor": 2.827, "rope_interleave": False},
                (593, 471, 270, 485, 489, 490, 491, 646, 757)),
    "mixtral": ("Mixtral", mixtral, mixtral.MixtralConfig, mixtral.MixtralForCausalLM,
                "838bed5e11bc714189302bfcb872c7f715a569c2dcc90c6345a45eb4d326c8b0",
                {"num_key_value_heads": 2, "num_local_experts": 4, "num_experts_per_tok": 2},
                (506, 346, 228, 360, 364, 365, 366, 561, 765)),
    "glm": ("GLM-4", glm, glm.GlmConfig, glm.GlmForCausalLM,
            "7a3a3dd498b5b52e315e8d06999b1f24227e0e75b7b4b89527f5d6e9a8d8d773",
            {"num_key_value_heads": 2, "head_dim": 8, "partial_rotary_factor": 0.5},
            (420, 302, 98, 316, 320, 321, 322, 473, 584)),
}


def build(model_id, seed):
    _, source, config_type, model_type, digest, settings, _ = MODELS[model_id]
    check_runtime(source, digest)
    config = config_type(
        vocab_size=259, hidden_size=32, intermediate_size=64, num_hidden_layers=3 if model_id == "mixtral" else 2,
        num_attention_heads=4, max_position_embeddings=CONTEXT,
        bos_token_id=0, eos_token_id=1, pad_token_id=2, attn_implementation="eager", **settings,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = model_type(config).eval()
        if model_id == "kimi_k2":
            # The upstream router and experts use empty parameters that checkpoints normally fill.
            for name, parameter in model.named_parameters():
                if name.endswith(".gate.weight"):
                    torch.nn.init.normal_(parameter, std=0.02)
    return model


def capture_forward(model_id, model, ids):
    _, source, _, _, _, _, lines = MODELS[model_id]
    embed, norm, attention, post, ffnorm, mlp, residual, final, head = lines
    observations = {"tokens": Observation(ids, None, "tokens")}
    attention_class = {
        "qwen2": qwen2.Qwen2Attention, "qwen3": qwen.Qwen3Attention, "kimi_k2": deepseek.DeepseekV3Attention,
        "glm": glm.GlmAttention, "mixtral": mixtral.MixtralAttention
    }[model_id]

    def record(key, tensor, line, view="sequence"):
        observations[key] = Observation(tensor.detach(), line, view)

    def variants(key, values, view):
        captured = {label: Observation(value.detach(), line, view) for label, value, line in values}
        first = next(iter(captured.values()))
        observations[key] = Observation(first.tensor, first.line, view, captured)

    def trace_attention(frame, event, _):
        if event != "line":
            return trace_attention
        state, line = frame.f_locals, frame.f_lineno
        prefix = f"d{state['self'].layer_idx + 1}-"
        if model_id == "kimi_k2":
            if line == 395:
                record(prefix + "latent", state["compressed_kv"], 394)
            if line == 412:
                variants(prefix + "mla", [(label, state[name], location) for label, name, location in
                         (("Q", "query_states", 409), ("K", "key_states", 410), ("V", "value_states", 398))], "heads")
        else:
            before, after, starts = {
                "qwen2": (158, 161, 154), "qwen3": (205, 208, 201), "glm": (195, 198, 191), "mixtral": (269, 272, 265),
            }[model_id]
            if line == before:
                variants(prefix + "qkv", [(label, state[name], starts + i) for i, (label, name) in
                         enumerate((("Q", "query_states"), ("K", "key_states"), ("V", "value_states")))], "heads")
            if line == after:
                variants(prefix + "rope", [(label, state[name], after - 2) for label, name in
                         (("Q", "query_states"), ("K", "key_states"))], "heads")
        return trace_attention

    moe_layers = {layer.block_sparse_moe: i for i, layer in enumerate(model.model.layers, 1)} if model_id == "mixtral" else {}

    def trace_router(frame, event, _arg):
        if event == "line" and frame.f_lineno == 118:
            state = frame.f_locals
            index = moe_layers[state["self"]]
            routes = [[{"id": expert, "weight": weight} for expert, weight in zip(experts, weights)]
                      for experts, weights in zip(state["selected_experts"].tolist(), state["routing_weights"].tolist())]
            observations[f"d{index}-router"] = Observation(state["router_logits"].detach(), 114, "matrix", routes=routes)
        return trace_router

    def trace_calls(frame, event, _):
        if event == "call" and frame.f_code is attention_class.forward.__code__:
            return trace_attention
        if event == "call" and moe_layers and frame.f_code is mixtral.MixtralSparseMoeBlock.forward.__code__:
            return trace_router
        return None

    with ExitStack() as cleanup:
        def hook(module, callback):
            cleanup.callback(module.register_forward_hook(callback).remove)

        def output(module, key, line, first=False):
            hook(module, lambda _m, _a, value: record(key, value[0] if first else value, line))

        def layer_hooks(layer, i):
            key = f"d{i}-"
            output(layer.input_layernorm, key + "norm", norm)
            output(layer.post_attention_layernorm, key + "ffnorm", ffnorm)
            cleanup.callback(layer.post_attention_layernorm.register_forward_pre_hook(
                lambda _m, args: record(key + "post", args[0], post)).remove)

            def attention_output(_m, _a, value):
                weights = value[1].detach()
                heads = {f"H{j+1}": Observation(weights[0, j], attention, "attention") for j in range(weights.shape[1])}
                observations[key + "attn"] = Observation(weights, attention, "attention", heads)

            hook(layer.self_attn, attention_output)
            if model_id == "mixtral":
                output(layer.block_sparse_moe, key + "mlp", mlp, first=True)
            elif isinstance(layer.mlp, deepseek.DeepseekV3MoE):
                def route(_m, _a, value):
                    variants(key + "router", [("Expert IDs", value[0], 142), ("Scaled weights", value[1], 147)], "matrix")
                hook(layer.mlp.gate, route)
                output(layer.mlp.shared_experts, key + "shared", 202)
            if model_id != "mixtral":
                output(layer.mlp, key + "mlp", mlp)
            output(layer, key + "out", residual, first=True)

        output(model.model.embed_tokens, "embed", embed)
        for i, layer in enumerate(model.model.layers, 1):
            layer_hooks(layer, i)
        output(model.model.norm, "norm", final)
        output(model.lm_head, "head", head)
        cleanup.callback(sys.settrace, sys.gettrace())
        sys.settrace(trace_calls)
        with torch.inference_mode():
            result = model(input_ids=ids, use_cache=False, output_attentions=True, output_hidden_states=True)
    expected = {"kimi_k2": 22, "mixtral": 31}.get(model_id, 20)
    if len(observations) != expected:
        raise RuntimeError(f"Expected {expected} observations; recorded {list(observations)}")
    return result, observations


def export(model_id, prompt, seed):
    title, source, _, _, digest, _, _ = MODELS[model_id]
    ids = byte_ids(prompt)
    result, observations = capture_forward(model_id, build(model_id, seed), ids)

    def group(key):
        if "-" in key:
            return key.partition("-")[0]
        return "input" if key in ("tokens", "embed") else "output"

    trace = make_snapshot(model_id, title, digest, prompt, seed, ids, result, observations, group)
    if source is deepseek:
        from trace_support import source_reference
        trace["model"]["reference"] = source_reference("deepseek_v3")
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--prompt", default="Hello!")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    torch.set_num_threads(1)
    document = export(args.model, args.prompt, args.seed)
    args.output.write_text(json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"Captured {len(document['steps'])} steps for {args.model}.")


if __name__ == "__main__":
    main()
