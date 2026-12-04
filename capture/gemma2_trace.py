"""Record Gemma 2's alternating local and global causal attention."""

import argparse
import inspect
import json
from pathlib import Path
import sys

import torch
from transformers import Gemma2Config, Gemma2ForCausalLM
from transformers.models.gemma2 import modeling_gemma2 as gemma2

from trace_support import CONTEXT, LIMITS, byte_ids, check_runtime, source_reference, window_tensor_view

VERSION = "5.25.1"
SOURCE_HASH = "b04cebb0b8c5637783742dcfdc462932da420236e00a1b1a6bb238a96a2a566d"
LAYERS = 4
DEFAULT_WINDOW = 6


def model_for(seed, window):
    config = Gemma2Config(vocab_size=259, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=8, query_pre_attn_scalar=8, max_position_embeddings=CONTEXT,
                          bos_token_id=0, eos_token_id=1, pad_token_id=2, sliding_window=window, use_cache=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Gemma2ForCausalLM(config).eval()
    model.set_attn_implementation("eager")
    return model


@torch.inference_mode()
def record(model, ids):
    steps, hooks = [], []
    projection_code = inspect.unwrap(gemma2.Gemma2Attention.forward).__code__
    eager_code = gemma2.eager_attention_forward.__code__

    def view(tensor, line, layout):
        return window_tensor_view(tensor, line, layout, "gemma2")

    def save(group, key, tensor, line, layout="sequence", **extra):
        steps.append({"group": group, "id": key, **view(tensor, line, layout), **extra})

    def hook(module, group, key, line, *, pre=False):
        if pre:
            handle = module.register_forward_pre_hook(lambda _module, args: save(group, key, args[0], line))
        else:
            handle = module.register_forward_hook(lambda _module, _args, value: save(group, key, value, line))
        hooks.append(handle)

    def save_heads(group, suffix, values, labels, lines):
        variants = [{"label": label, **view(value, line, "heads")}
                    for label, value, line in zip(labels, values, lines, strict=True)]
        save(group, group + "-" + suffix, values[0], lines[0], "heads", variants=variants)

    def save_matrix_heads(group, suffix, matrix, line, layout, **extra):
        variants = [{"label": f"H{i + 1}", **view(head, line, layout)} for i, head in enumerate(matrix[0])]
        save(group, group + "-" + suffix, matrix, line, layout, variants=variants, **extra)

    def eager_lines(frame, event, value):
        local = frame.f_locals
        group = f"d{local['module'].layer_idx + 1}"
        if event == "line" and frame.f_lineno == 199:
            save_matrix_heads(group, "softcap", local["attn_weights"], 198, "attention-scores")
        elif event == "line" and frame.f_lineno == 200:
            save(group, group + "-mask", local["attention_mask"], 200, "mask")
        elif event == "return" and value is not None:
            save_matrix_heads(group, "attn", value[1], 203, "attention", attention={"causal": True})
        return eager_lines

    def projection_lines(frame, event, _value):
        if event == "line" and frame.f_lineno == 256:
            local = frame.f_locals
            group = f"d{local['self'].layer_idx + 1}"
            save_heads(group, "qkv", (local["query_states"], local["key_states"], local["value_states"]),
                       "QKV", (252, 253, 254))
        return projection_lines

    def trace_calls(frame, _event, _value):
        if frame.f_code is projection_code:
            return projection_lines
        if frame.f_code is eager_code:
            local = frame.f_locals
            group = f"d{local['module'].layer_idx + 1}"
            save_heads(group, "rope", (local["query"], local["key"]), "QK", (257, 257))
            return eager_lines
        return None

    save("input", "tokens", ids, None, "tokens", tokens=ids[0].tolist())
    hook(model.model.embed_tokens, "input", "embed", 343)
    for i, layer in enumerate(model.model.layers, 1):
        group = f"d{i}"
        hook(layer.input_layernorm, group, group + "-norm", 309)
        hook(layer.self_attn.o_proj, group, group + "-projection", 280)
        hook(layer.post_attention_layernorm, group, group + "-post-attn", 320)
        hook(layer.pre_feedforward_layernorm, group, group + "-residual", 321, pre=True)
        hook(layer.pre_feedforward_layernorm, group, group + "-ffnorm", 324)
        hook(layer.mlp, group, group + "-mlp", 81)
        hook(layer.post_feedforward_layernorm, group, group + "-post-ff", 326)
        hook(layer, group, group + "-out", 327)
    hook(model.model.norm, "output", "norm", 450)
    hook(model.lm_head, "output", "raw-head", 519)

    previous = sys.gettrace()
    try:
        sys.settrace(trace_calls)
        output = model(input_ids=ids, use_cache=False)
    finally:
        sys.settrace(previous)
        for handle in hooks:
            handle.remove()
    save("output", "head", output.logits, 523)
    return steps, output


def export(prompt, seed=42, window=DEFAULT_WINDOW):
    check_runtime(gemma2, SOURCE_HASH, version=VERSION)
    if not 1 <= window <= CONTEXT:
        raise ValueError(f"Window must be between 1 and {CONTEXT}.")
    ids = byte_ids(prompt)
    model = model_for(seed, window)
    steps, output = record(model, ids)
    ranked = output.logits[0, -1].softmax(dim=-1).topk(5)
    return {
        "format": "tensor-atlas-trace", "version": 1,
        "model": {"id": "gemma2", "name": "Gemma 2", "reference": source_reference("gemma2", version=VERSION)},
        "runtime": {
            "kind": "hf-gemma2-pytorch", "engine": "PyTorch", "torchVersion": str(torch.__version__),
            "transformersVersion": VERSION, "attentionBackend": "eager", "device": "cpu", "useCache": False,
            "weights": "seeded-random", "seed": seed, "tokenizer": "utf8-bytes", "sourceSha256": SOURCE_HASH,
        },
        "inputs": {"source": prompt, "slidingWindow": window, "layerTypes": model.config.layer_types},
        "tokens": ids[0].tolist(), "steps": steps, "limits": LIMITS,
        "output": {"nextTokens": [{"id": i, "p": p} for i, p in zip(ranked.indices.tolist(), ranked.values.tolist())]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Compare local and global.")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    torch.set_num_threads(1)
    try:
        snapshot = export(args.prompt, args.seed, args.window)
        args.output.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                               encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Captured {len(snapshot['steps'])} steps in {args.output}.")


if __name__ == "__main__":
    main()
