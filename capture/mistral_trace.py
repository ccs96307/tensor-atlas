"""Record Mistral's eager sliding-window mask and attention at every decoder layer."""

import argparse
import inspect
import json
from pathlib import Path
import sys

import torch
from transformers import MistralConfig, MistralForCausalLM
from transformers.models.mistral import modeling_mistral as mistral

from trace_support import CONTEXT, LIMITS, Observation, byte_ids, check_runtime, sample, source_reference

VERSION = "5.25.1"
SOURCE_HASH = "28da84fbf15a182ed8dd0288035678d77ba0cdb263269f876e7c809e3f57d265"
LAYERS = 3
DEFAULT_WINDOW = 6
FULL_CONTEXT = {"rows": CONTEXT, "columns": CONTEXT}


def model_for(seed, window):
    config = MistralConfig(vocab_size=259, hidden_size=32, intermediate_size=64, num_hidden_layers=LAYERS,
                           num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=CONTEXT,
                           bos_token_id=0, eos_token_id=1, pad_token_id=2, sliding_window=window, use_cache=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = MistralForCausalLM(config).eval()
    model.set_attn_implementation("eager")
    return model


def tensor_view(tensor, line, layout):
    # The additive mask has one broadcast head. Preserve that axis in shape metadata.
    value = tensor[0, 0] if layout == "mask" else tensor
    limits = FULL_CONTEXT if layout in ("mask", "attention") else LIMITS
    view = sample(Observation(value, line, "matrix" if layout == "mask" else layout), limits=limits)
    view.update(shape=list(tensor.shape), layout=layout)
    view["capture"]["file"] = "mistral" if line else None
    return view


@torch.inference_mode()
def record(model, ids):
    steps, hooks = [], []
    attention_code = inspect.unwrap(mistral.MistralAttention.forward).__code__
    eager_code = mistral.eager_attention_forward.__code__

    def save(group, key, tensor, line, layout="sequence", **extra):
        steps.append({"group": group, "id": key, **tensor_view(tensor, line, layout), **extra})

    def hook(module, group, key, line, *, pre=False):
        if pre:
            handle = module.register_forward_pre_hook(lambda _module, args: save(group, key, args[0], line))
        else:
            handle = module.register_forward_hook(lambda _module, _args, value: save(group, key, value, line))
        hooks.append(handle)

    def save_heads(group, suffix, tensors, labels, lines):
        views = [{"label": label, **tensor_view(value, line, "heads")}
                 for label, value, line in zip(labels, tensors, lines, strict=True)]
        save(group, group + "-" + suffix, tensors[0], lines[0], "heads", variants=views)

    def eager_lines(frame, event, value):
        local = frame.f_locals
        group = f"d{local['module'].layer_idx + 1}"
        if event == "line" and frame.f_lineno == 111:
            save(group, group + "-mask", local["attention_mask"], 111, "mask")
        elif event == "return" and value is not None:
            weights = value[1]
            variants = [{"label": f"H{i + 1}", **tensor_view(head, 113, "attention")}
                        for i, head in enumerate(weights[0])]
            save(group, group + "-attn", weights, 113, "attention", variants=variants, attention={"causal": True})
        return eager_lines

    def projection_lines(frame, event, _value):
        if event == "line" and frame.f_lineno == 155:
            local = frame.f_locals
            group = f"d{local['self'].layer_idx + 1}"
            save_heads(group, "qkv", (local["query_states"], local["key_states"], local["value_states"]),
                       "QKV", (151, 152, 153))
        return projection_lines

    def trace_calls(frame, _event, _value):
        if frame.f_code is attention_code:
            return projection_lines
        if frame.f_code is eager_code:
            local = frame.f_locals
            group = f"d{local['module'].layer_idx + 1}"
            save_heads(group, "rope", (local["query"], local["key"]), "QK", (156, 156))
            return eager_lines
        return None

    save("input", "tokens", ids, None, "tokens", tokens=ids[0].tolist())
    hook(model.model.embed_tokens, "input", "embed", 345)
    for i, layer in enumerate(model.model.layers, 1):
        group = f"d{i}"
        hook(layer.input_layernorm, group, group + "-norm", 224)
        hook(layer.self_attn.o_proj, group, group + "-projection", 178)
        hook(layer.post_attention_layernorm, group, group + "-residual", 235, pre=True)
        hook(layer.post_attention_layernorm, group, group + "-ffnorm", 239)
        hook(layer.mlp, group, group + "-mlp", 47)
        hook(layer, group, group + "-out", 241)
    hook(model.model.norm, "output", "norm", 377)
    hook(model.lm_head, "output", "head", 444)

    previous = sys.gettrace()
    try:
        sys.settrace(trace_calls)
        output = model(input_ids=ids, use_cache=False)
    finally:
        sys.settrace(previous)
        for handle in hooks:
            handle.remove()
    return steps, output


def export(prompt, seed=42, window=DEFAULT_WINDOW):
    check_runtime(mistral, SOURCE_HASH, version=VERSION)
    if not 1 <= window <= CONTEXT:
        raise ValueError(f"Window must be between 1 and {CONTEXT}.")
    ids = byte_ids(prompt)
    steps, output = record(model_for(seed, window), ids)
    ranked = output.logits[0, -1].softmax(dim=-1).topk(5)
    return {
        "format": "tensor-atlas-trace", "version": 1,
        "model": {"id": "mistral", "name": "Mistral", "reference": source_reference("mistral", version=VERSION)},
        "runtime": {
            "kind": "hf-mistral-pytorch", "engine": "PyTorch", "torchVersion": str(torch.__version__),
            "transformersVersion": VERSION, "attentionBackend": "eager", "device": "cpu", "useCache": False,
            "weights": "seeded-random", "seed": seed, "tokenizer": "utf8-bytes", "sourceSha256": SOURCE_HASH,
        },
        "inputs": {"source": prompt, "slidingWindow": window},
        "tokens": ids[0].tolist(),
        "steps": steps,
        "limits": LIMITS,
        "output": {"nextTokens": [{"id": i, "p": p} for i, p in zip(ranked.indices.tolist(), ranked.values.tolist())]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Watch the window move.")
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
