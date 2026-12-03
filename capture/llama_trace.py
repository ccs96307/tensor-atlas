"""Record a single forward pass through the pinned Hugging Face Llama source."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
from contextlib import ExitStack
from dataclasses import dataclass, field

import torch
import transformers
from transformers.models.llama import modeling_llama as llama


VERSION = "4.53.3"
TORCH_VERSION = "2.7.1"
REFERENCE = (
    "https://github.com/huggingface/transformers/blob/v" + VERSION
    + "/src/transformers/models/llama/modeling_llama.py"
)
SOURCE_SHA256 = "4b18e2aec9f94e1545a9abc5cdbd11cf3834b9df68402d16cb69415cc5fd4c50"
LIMITS = {"rows": 12, "columns": 16}
CONTEXT = 40
DEFAULT_PROMPT = "Hello, Llama!"


@dataclass
class Observation:
    tensor: torch.Tensor
    line: int | None
    view: str = "sequence"
    variants: dict[str, "Observation"] = field(default_factory=dict)


def source_line(function, statement):
    lines, start = inspect.getsourcelines(function)
    matches = [start + i for i, line in enumerate(lines) if line.strip().startswith(statement)]
    if len(matches) != 1:
        raise RuntimeError(f"Could not locate pinned Llama source statement: {statement}")
    return matches[0]


def build_model(seed):
    if torch.__version__.split("+", 1)[0] != TORCH_VERSION:
        raise RuntimeError(f"Install torch=={TORCH_VERSION} before capturing.")
    if transformers.__version__ != VERSION:
        raise RuntimeError(f"Install transformers=={VERSION} before capturing.")
    source_hash = hashlib.sha256(Path(inspect.getfile(llama)).read_bytes()).hexdigest()
    if source_hash != SOURCE_SHA256:
        raise RuntimeError("The installed modeling_llama.py differs from the pinned release.")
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


def byte_ids(prompt):
    values = list(prompt.encode("utf-8"))
    if len(values) >= CONTEXT:
        raise ValueError(f"Limit the prompt to {CONTEXT - 1} UTF-8 bytes.")
    return torch.tensor([[0, *(value + 3 for value in values)]], dtype=torch.long)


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


def sample(observation):
    tensor = observation.tensor
    if observation.view == "heads":
        # Preserve HF's [batch, heads, sequence, head width] shape as metadata.
        rows = tensor[0].transpose(0, 1).flatten(1)
    elif observation.view == "attention":
        rows = tensor[0, 0] if tensor.ndim == 4 else tensor
    else:
        rows = tensor if observation.view == "tokens" else tensor[0]
    height, width = rows.shape
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "layout": observation.view,
        "storedView": [height, width],
        "values": rows[:LIMITS["rows"], :LIMITS["columns"]].cpu().tolist(),
        "truncated": height > LIMITS["rows"] or width > LIMITS["columns"],
        "capture": {"kind": "upstream" if observation.line else "input", "line": observation.line},
    }


def export_trace(prompt, seed):
    ids = byte_ids(prompt)
    model = build_model(seed)
    output, observations = capture_forward(model, ids)
    ranked = torch.softmax(output.logits[0, -1], dim=-1).topk(5)
    steps = []
    for key, observation in observations.items():
        group = int(key.partition("-")[0]) if "-" in key else "input" if key in ("tokens", "embed") else "output"
        entry = {"id": key, "group": group, **sample(observation)}
        if key == "tokens":
            entry["tokens"] = ids[0].tolist()
        if observation.variants:
            entry["variants"] = [{"label": label, **sample(view)} for label, view in observation.variants.items()]
        if observation.view == "attention":
            entry["attention"] = {"causal": True}
        steps.append(entry)

    return {
        "format": "tensor-atlas-trace",
        "version": 1,
        "model": {"id": "llama", "name": "Llama", "reference": REFERENCE},
        "runtime": {
            "kind": "hf-llama-pytorch", "engine": "PyTorch", "torchVersion": str(torch.__version__),
            "transformersVersion": VERSION, "attentionBackend": "eager", "device": "cpu",
            "weights": "seeded-random", "seed": seed, "tokenizer": "utf8-bytes", "useCache": False,
            "sourceSha256": SOURCE_SHA256,
        },
        "inputs": {"source": prompt},
        "tokens": ids[0].tolist(),
        "output": {"nextTokens": [{"id": i, "p": p} for i, p in zip(ranked.indices.tolist(), ranked.values.tolist())]},
        "limits": LIMITS,
        "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    # This small CPU model benefits from avoiding thread-pool startup overhead.
    torch.set_num_threads(1)
    try:
        snapshot = export_trace(args.prompt, args.seed)
        args.output.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Captured {len(snapshot['steps'])} steps from one PyTorch forward pass in {args.output}.")


if __name__ == "__main__":
    main()
