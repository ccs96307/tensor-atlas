"""Capture the pinned Hugging Face ViT image classifier as a Tensor Atlas trace."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageOps
import torch
from transformers import ViTConfig, ViTForImageClassification
from transformers.models.vit import modeling_vit as vit

from trace_support import Observation, check_runtime, sample, source_reference

VERSION = "5.25.1"
SOURCE_HASH = "918bf2cb437bdcfcff35dc97f3cc9ada55c7acda8f0d5caa6d5e8004a4dc4765"
SIZE = 16
PATCH = 4
LAYERS = 3
CLASSES = 5
PREVIEW = {"rows": 17, "columns": 17}


def read_image(path=None):
    if path is not None:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC).tobytes()
    return bytes(channel for y in range(SIZE) for x in range(SIZE) for channel in (
        (255, 218, 144) if (x - 10) ** 2 + (y - 4) ** 2 <= 9 else
        (108, 214, 207) if y >= 12 + (x % 5) // 2 else
        (96, 131, 221) if y >= 10 - x // 5 else (36 + y * 3, 28 + y * 2, 67 + y * 4)
    ))


def pixel_tensor(rgb):
    return (torch.tensor(list(rgb), dtype=torch.float32).reshape(SIZE, SIZE, 3).permute(2, 0, 1) / 127.5 - 1).unsqueeze(0)


def model_for(seed):
    config = ViTConfig(image_size=SIZE, patch_size=PATCH, hidden_size=32, intermediate_size=64,
                       num_hidden_layers=LAYERS, num_attention_heads=4, num_labels=CLASSES)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = ViTForImageClassification(config).eval()
    model.set_attn_implementation("eager")
    return model


def tensor_view(tensor, line, layout, *, derived=False):
    if layout == "image":
        display = tensor[0].permute(1, 0, 2).flatten(1)
    elif layout == "patches":
        display = tensor.flatten(1)
    elif layout == "conv-grid":
        display = tensor[0].flatten(1).transpose(0, 1)
    else:
        display = tensor
    sampled_layout = "matrix" if layout in ("image", "patches", "conv-grid") else layout
    view = sample(Observation(display, line, sampled_layout), limits=PREVIEW)
    view.update(shape=list(tensor.shape), layout=layout)
    view["capture"]["file"] = "vit" if line else None
    if derived:
        view["capture"]["kind"] = "derived"
    return view


@torch.inference_mode()
def record(model, pixels):
    steps, hooks = [], []
    layers = {block: f"v{i + 1}" for i, block in enumerate(model.vit.layers)}
    attention_layers = {block.attention: group for block, group in layers.items()}
    embedding = model.vit.embeddings
    patch_projection = embedding.patch_embeddings.projection

    def save(group, key, value, line, layout="sequence", **extra):
        steps.append({"id": key, "group": group, **tensor_view(value, line, layout), **extra})

    def hook(module, group, key, line, layout="sequence", pick=lambda value: value):
        hooks.append(module.register_forward_hook(
            lambda _module, _args, output: save(group, key, pick(output), line, layout)
        ))

    def observe_image(_module, args):
        image = args[0]
        save("image", "pixels", image, None, "image")
        patches = image[0].unfold(1, PATCH, PATCH).unfold(2, PATCH, PATCH)
        patches = patches.permute(1, 2, 0, 3, 4).reshape(-1, 3, PATCH, PATCH)
        steps.append({"id": "patches", "group": "image", **tensor_view(patches, None, "patches", derived=True),
                      "variants": [{"label": color, **tensor_view(channel, None, "patches", derived=True)}
                                   for color, channel in zip(("Red", "Green", "Blue"), patches.unbind(dim=1), strict=True)]})

    def attention_view(group, operation, weights, line, *, softmax=True):
        variants = [{"label": f"H{i + 1}", **tensor_view(head, line, "attention")}
                    for i, head in enumerate(weights[0])]
        # Scores also use a head view, without probability-range constraints.
        save(group, group + "-" + operation, weights, line, "attention", variants=variants,
             **({"attention": {"causal": False}} if softmax else {}))

    def observe_line(frame, event, arg):
        if event != "line":
            return observe_line
        local, line = frame.f_locals, frame.f_lineno
        if frame.f_code is vit.ViTEmbeddings.forward.__code__ and line == 149:
            save("image", "cls-embed", local["embeddings"], 147)
        elif frame.f_code is vit.eager_attention_forward.__code__:
            group = attention_layers[local["module"]]
            if line == 174:
                names = ("query", "key", "value")
                variants = [{"label": label, **tensor_view(local[name], 216 + i, "heads")}
                            for i, (name, label) in enumerate(zip(names, "QKV", strict=True))]
                save(group, group + "-qkv", local["query"], 216, "heads", variants=variants)
            elif line == 180:
                attention_view(group, "scores", local["attn_weights"], 178, softmax=False)
            elif line == 184:
                attention_view(group, "attn", local["attn_weights"], 183)
        return observe_line

    codes = {vit.ViTEmbeddings.forward.__code__, vit.eager_attention_forward.__code__}

    def trace_calls(frame, _event, _arg):
        return observe_line if frame.f_code in codes else None

    def pre_hook(module, group, key, line, layout="sequence"):
        hooks.append(module.register_forward_pre_hook(
            lambda _module, args: save(group, key, args[0], line, layout)
        ))

    hooks.append(patch_projection.register_forward_pre_hook(observe_image))
    hook(patch_projection, "image", "conv", 69, "conv-grid")
    hook(embedding.patch_embeddings, "image", "patch-embed", 69)
    hook(embedding, "image", "positions", 157)
    for block, group in layers.items():
        hook(block.layernorm_before, group, group + "-norm", 274)
        hook(block.attention.o_proj, group, group + "-projection", 236)
        pre_hook(block.layernorm_after, group, group + "-attn-residual", 277)
        hook(block.layernorm_after, group, group + "-ffnorm", 281)
        hook(block.mlp.fc1, group, group + "-fc1", 250)
        hook(block.mlp.activation_fn, group, group + "-gelu", 251)
        hook(block.mlp.fc2, group, group + "-fc2", 252)
        hook(block, group, group + "-out", 284)
    hook(model.vit.layernorm, "output", "norm", 384)
    pre_hook(model.classifier, "output", "cls-readout", 545, "matrix")
    hook(model.classifier, "output", "classification", 546, "matrix")
    previous = sys.gettrace()
    try:
        sys.settrace(trace_calls)
        output = model(pixel_values=pixels)
    finally:
        sys.settrace(previous)
        for handle in hooks:
            handle.remove()
    return steps, output


def export(seed=42, image=None):
    check_runtime(vit, SOURCE_HASH, version=VERSION)
    rgb = read_image(image)
    steps, output = record(model_for(seed), pixel_tensor(rgb))
    ranked = output.logits[0].softmax(dim=-1).topk(CLASSES)
    return {
        "format": "tensor-atlas-trace", "version": 1,
        "model": {"id": "vit", "name": "Vision Transformer", "reference": source_reference("vit", version=VERSION)},
        "runtime": {
            "kind": "hf-vit-pytorch", "engine": "PyTorch", "torchVersion": str(torch.__version__),
            "transformersVersion": VERSION, "attentionBackend": "eager", "device": "cpu",
            "weights": "seeded-random", "seed": seed, "tokenizer": None, "useCache": False, "sourceSha256": SOURCE_HASH,
        },
        "inputs": {"image": {"width": SIZE, "height": SIZE, "rgb": list(rgb)}},
        "tokens": [], "limits": PREVIEW, "steps": steps,
        "output": {"classes": [{"id": i, "p": p} for i, p in zip(ranked.indices.tolist(), ranked.values.tolist())]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    torch.set_num_threads(1)
    try:
        snapshot = export(args.seed, args.image)
        args.output.write_text(json.dumps(snapshot, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Captured {len(snapshot['steps'])} steps in {args.output}.")


if __name__ == "__main__":
    main()
