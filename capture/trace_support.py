"""Shared tensor serialization and CLI for pinned Transformers captures."""

import argparse
from dataclasses import dataclass, field
import hashlib
import inspect
import json
from pathlib import Path

import torch
import transformers

VERSION = "4.53.3"
TORCH_VERSION = "2.7.1"
LIMITS = {"rows": 12, "columns": 16}
CONTEXT = 40


def source_reference(model_id, *, version=VERSION):
    return (
        f"https://github.com/huggingface/transformers/blob/v{version}"
        f"/src/transformers/models/{model_id}/modeling_{model_id}.py"
    )


def check_runtime(module, expected_hash, *, version=VERSION):
    if torch.__version__.split("+", 1)[0] != TORCH_VERSION:
        raise RuntimeError(f"Install torch=={TORCH_VERSION} before capturing.")
    if transformers.__version__ != version:
        raise RuntimeError(f"Install transformers=={version} before capturing.")
    actual_hash = hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        raise RuntimeError(f"The installed {module.__name__.rsplit('.', 1)[-1]}.py differs from the pinned release.")


@dataclass
class Observation:
    tensor: torch.Tensor
    line: int | None
    view: str = "sequence"
    variants: dict[str, "Observation"] = field(default_factory=dict)
    causal: bool = True
    routes: list | None = None


def source_line(function, statement):
    lines, start = inspect.getsourcelines(function)
    matches = [start + i for i, line in enumerate(lines) if line.strip().startswith(statement)]
    if len(matches) != 1:
        raise RuntimeError(f"Could not locate pinned Llama source statement: {statement}")
    return matches[0]


def byte_ids(prompt):
    values = list(prompt.encode("utf-8"))
    if len(values) >= CONTEXT:
        raise ValueError(f"Limit the prompt to {CONTEXT - 1} UTF-8 bytes.")
    return torch.tensor([[0, *(value + 3 for value in values)]], dtype=torch.long)


def sample(observation, *, limits=LIMITS):
    tensor = observation.tensor
    if observation.view == "heads":
        # Preserve HF's [batch, heads, sequence, head width] shape as metadata.
        rows = tensor[0].transpose(0, 1).flatten(1)
    elif observation.view in ("attention", "bias"):
        rows = tensor[0, 0] if tensor.ndim == 4 else tensor
    else:
        rows = tensor if observation.view in ("tokens", "matrix") else tensor[0]
    height, width = rows.shape
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "layout": observation.view,
        "storedView": [height, width],
        "values": rows[:limits["rows"], :limits["columns"]].cpu().tolist(),
        "truncated": height > limits["rows"] or width > limits["columns"],
        "capture": {"kind": "upstream" if observation.line else "input", "line": observation.line},
    }


def make_snapshot(model_id, name, source_hash, prompt, seed, ids, output, observations, groups, decoder_prefix=None):
    logits = getattr(output, "logits", None)
    ranked = torch.softmax(logits[0, -1], dim=-1).topk(5) if logits is not None else None
    steps = []
    for key, observation in observations.items():
        entry = {"id": key, "group": groups(key), **sample(observation)}
        if observation.view == "tokens":
            entry["tokens"] = observation.tensor[0].tolist()
        if observation.variants:
            entry["variants"] = [{"label": label, **sample(view)} for label, view in observation.variants.items()]
        if observation.routes is not None:
            entry["routes"] = observation.routes
        if observation.view == "attention":
            entry["attention"] = {"causal": observation.causal}
        steps.append(entry)
    return {
        "format": "tensor-atlas-trace",
        "version": 1,
        "model": {"id": model_id, "name": name, "reference": source_reference(model_id)},
        "runtime": {
            "kind": f"hf-{model_id}-pytorch", "engine": "PyTorch", "torchVersion": str(torch.__version__),
            "transformersVersion": VERSION, "attentionBackend": "eager", "device": "cpu",
            "weights": "seeded-random", "seed": seed, "tokenizer": "utf8-bytes", "useCache": False,
            "sourceSha256": source_hash,
        },
        "inputs": {"source": prompt, **({"decoderPrefix": decoder_prefix} if decoder_prefix is not None else {})},
        "tokens": ids[0].tolist(),
        "output": {"nextTokens": ([{"id": i, "p": p} for i, p in zip(ranked.indices.tolist(), ranked.values.tolist())]
                                  if ranked is not None else [])},
        "limits": LIMITS,
        "steps": steps,
    }


def capture_cli(description, default_prompt, exporter):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--prompt", default=default_prompt)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    torch.set_num_threads(1)
    try:
        snapshot = exporter(args.prompt, args.seed)
        args.output.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Captured {len(snapshot['steps'])} steps from one PyTorch forward pass in {args.output}.")


def window_tensor_view(tensor, line, layout, file):
    # The additive mask has one broadcast head. Preserve that axis in shape metadata.
    value = tensor[0, 0] if layout == "mask" else tensor
    limits = {"rows": CONTEXT, "columns": CONTEXT} if layout in ("mask", "attention", "attention-scores") else LIMITS
    sampled_layout = {"mask": "matrix", "attention-scores": "attention"}.get(layout, layout)
    view = sample(Observation(value, line, sampled_layout), limits=limits)
    view.update(shape=list(tensor.shape), layout=layout)
    view["capture"]["file"] = file if line else None
    return view
