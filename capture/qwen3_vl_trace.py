"""Capture a single Qwen3-VL image and text prefill, including DeepStack."""

import argparse
import json
from pathlib import Path
import sys

import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig, Qwen3VLVisionConfig

from image_inputs import SIZE, pixel_tensor, read_image
from trace_support import CONTEXT, LIMITS, Observation, check_runtime, sample, source_reference, window_tensor_view

VERSION = "5.25.1"
SOURCE_HASH = "7f89585536be4f97f77cb37c8f3d5d80720fd541f6b81fe3b620fbac1e68117b"
IMAGE_ID = 259
PATCH = 4


def model_for(seed):
    vision = Qwen3VLVisionConfig(depth=3, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=PATCH,
                                 out_hidden_size=32, num_position_embeddings=16, deepstack_visual_indexes=(0, 1, 2))
    text = Qwen3VLTextConfig(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=CONTEXT,
                             pad_token_id=2, use_cache=False,
                             rope_parameters={"rope_type": "default", "rope_theta": 500000.0, "mrope_section": [2, 1, 1]})
    config = Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=IMAGE_ID, video_token_id=260)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Qwen3VLForConditionalGeneration(config).eval()
    model.set_attn_implementation("eager")
    return model


def arguments_for(rgb, prompt):
    encoded = prompt.encode("utf-8")
    if len(encoded) > CONTEXT - 5:
        raise ValueError("Limit the prompt to 35 UTF-8 bytes.")
    ids = torch.tensor([[0, *([IMAGE_ID] * 4), *(byte + 3 for byte in encoded)]])
    # Pack the still frame twice on the temporal axis and place each 2 × 2 neighborhood contiguously.
    image = pixel_tensor(rgb)[0]
    patches = image.reshape(3, 2, 2, PATCH, 2, 2, PATCH).permute(1, 4, 2, 5, 0, 3, 6)
    packed = patches.unsqueeze(-3).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(16, -1)
    return {"input_ids": ids, "pixel_values": packed, "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "mm_token_type_ids": (ids == IMAGE_ID).int(), "use_cache": False}


def view(tensor, line, layout):
    if layout not in ("patches", "mrope"):
        return window_tensor_view(tensor, line, layout, "qwen3_vl")
    matrix = tensor[:, 0] if layout == "mrope" else tensor
    preview = {"rows": 3, "columns": CONTEXT} if layout == "mrope" else {"rows": 16, "columns": 16}
    result = sample(Observation(matrix, line, "matrix"), limits=preview)
    result.update(shape=list(tensor.shape), layout=layout)
    result["capture"]["file"] = "qwen3_vl" if line else None
    return result


@torch.inference_mode()
def record(model, arguments):
    core = model.model
    vision = core.visual
    text = core.language_model
    steps, hooks = [], []
    vision_groups = {block.attn: f"v{i + 1}" for i, block in enumerate(vision.blocks)}
    injection = 0

    def save(group, key, tensor, line, layout="sequence", **extra):
        steps.append({"group": group, "id": key, **view(tensor, line, layout), **extra})

    def hook(module, group, key, line, layout="sequence"):
        hooks.append(module.register_forward_hook(
            lambda _module, _args, output: save(group, key, output, line, layout)
        ))

    def eager_return(frame, event, value):
        if event == "return" and value is not None:
            module = frame.f_locals["module"]
            visual = module in vision_groups
            group = vision_groups[module] if visual else f"d{module.layer_idx + 1}"
            weights = value[1]
            variants = [{"label": f"H{i + 1}", **view(head, 236, "attention")} for i, head in enumerate(weights[0])]
            save(group, group + "-attn", weights, 236, "attention", variants=variants, attention={"causal": not visual})
        return eager_return

    def placeholder_return(_frame, event, value):
        if event == "return" and value is not None:
            save("fusion", "image-mask", value[0], 1069)
        return placeholder_return

    def injection_return(frame, event, value):
        nonlocal injection
        if event == "return" and value is not None:
            injection += 1
            group = f"d{injection}"
            before = before_injection.pop(group)
            variants = [{"label": label, **view(tensor, line, layout)} for label, tensor, line, layout in (
                ("After addition", value, 847, "sequence"),
                ("Before addition", before, 823, "sequence"),
                ("Visual addend", frame.f_locals["visual_embeds"], 844, "matrix"),
            )]
            save(group, group + "-inject", value, 847, variants=variants)
        return injection_return

    callbacks = {qwen.eager_attention_forward.__code__: eager_return,
                 qwen.Qwen3VLModel.get_placeholder_mask.__code__: placeholder_return,
                 qwen.Qwen3VLTextModel._deepstack_process.__code__: injection_return}

    def trace_calls(frame, _event, _value):
        callback = callbacks.get(frame.f_code)
        if callback is not None:
            frame.f_trace_lines = False
        return callback

    ids = arguments["input_ids"]
    save("text", "tokens", ids, None, "tokens", tokens=ids[0].tolist())
    hook(text.embed_tokens, "text", "embed", 1162)
    def record_vision_input(_module, args, kwargs):
        save("image", "pixels", args[0], None, "patches")
        save("image", "image-grid", kwargs["grid_thw"], None, "matrix")

    hooks.append(vision.register_forward_pre_hook(record_vision_input, with_kwargs=True))
    hook(vision.patch_embed, "image", "patch-embed", 106, "matrix")
    hooks.append(vision.rotary_pos_emb.register_forward_pre_hook(
        lambda _module, args: save("image", "vision-pos", args[0], 695, "matrix")
    ))
    for i, block in enumerate(vision.blocks, 1):
        group = f"v{i}"
        hook(block, group, group + "-out", 353, "matrix")
        hook(vision.deepstack_merger_list[i - 1], group, group + "-deepstack", 711, "matrix")
    hook(vision.merger, "projector", "project", 716, "matrix")
    hooks.append(text.register_forward_pre_hook(
        lambda _module, _args, kw: save("fusion", "fusion", kw["inputs_embeds"], 1185), with_kwargs=True
    ))
    hooks.append(text.rotary_emb.register_forward_pre_hook(
        lambda _module, args: save("fusion", "mrope", args[1], 811, "mrope")
    ))

    before_injection = {}

    def layer_output(group):
        def observe(_module, _args, output):
            if group != "d4":
                before_injection[group] = output
            save(group, group + "-out", output, 598)
        return observe

    for i, layer in enumerate(text.layers, 1):
        group = f"d{i}"
        hook(layer.input_layernorm, group, group + "-norm", 581)
        hook(layer.mlp, group, group + "-mlp", 597)
        hooks.append(layer.register_forward_hook(layer_output(group)))
    hook(text.norm, "output", "norm", 833)
    hook(model.lm_head, "output", "head", 1365)

    previous = sys.gettrace()
    try:
        sys.settrace(trace_calls)
        output = model(**arguments)
    finally:
        sys.settrace(previous)
        for handle in hooks:
            handle.remove()
    return steps, output


def export(prompt, seed=42, image=None):
    check_runtime(qwen, SOURCE_HASH, version=VERSION)
    rgb = read_image(image)
    arguments = arguments_for(rgb, prompt)
    steps, output = record(model_for(seed), arguments)
    top = output.logits[0, -1].softmax(dim=-1).topk(5)
    return {
        "format": "tensor-atlas-trace", "version": 1,
        "model": {"id": "qwen3_vl", "name": "Qwen3-VL", "reference": source_reference("qwen3_vl", version=VERSION)},
        "runtime": {
            "kind": "hf-qwen3_vl-pytorch", "engine": "PyTorch", "torchVersion": str(torch.__version__),
            "transformersVersion": VERSION, "attentionBackend": "eager", "device": "cpu", "useCache": False,
            "weights": "seeded-random", "seed": seed, "tokenizer": "utf8-bytes", "sourceSha256": SOURCE_HASH,
        },
        "inputs": {"source": prompt, "image": {"width": SIZE, "height": SIZE, "rgb": list(rgb)}},
        "tokens": arguments["input_ids"][0].tolist(), "steps": steps, "limits": LIMITS,
        "output": {"nextTokens": [{"id": i, "p": p} for i, p in zip(top.indices.tolist(), top.values.tolist())]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Describe the image.")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    torch.set_num_threads(1)
    try:
        data = export(args.prompt, args.seed, args.image)
        args.output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                               encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Captured {len(data['steps'])} steps in {args.output}.")


if __name__ == "__main__":
    main()
