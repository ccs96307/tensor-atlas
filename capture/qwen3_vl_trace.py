"""Capture a single Qwen3-VL multimodal prefill, including DeepStack."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image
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
VIDEO_ID = 260
VISION_START = 261
VISION_END = 262
VIDEO_CONTEXT = 64
VIDEO_HEIGHT = 8


def model_for(seed, video=False):
    vision = Qwen3VLVisionConfig(depth=3, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=PATCH,
                                 out_hidden_size=32, num_position_embeddings=16, deepstack_visual_indexes=(0, 1, 2))
    text = Qwen3VLTextConfig(vocab_size=263 if video else 260, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=VIDEO_CONTEXT if video else CONTEXT,
                             pad_token_id=2, use_cache=False,
                             rope_parameters={"rope_type": "default", "rope_theta": 500000.0, "mrope_section": [2, 1, 1]})
    config = Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=IMAGE_ID, video_token_id=VIDEO_ID,
                          vision_start_token_id=VISION_START, vision_end_token_id=VISION_END)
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


def read_clip(path=None):
    if path is None:
        frames = [bytes(channel for y in range(VIDEO_HEIGHT) for x in range(SIZE) for channel in (
            (249, 202, 126) if (x - center) ** 2 + (y - 3) ** 2 <= 4 else
            (84, 190, 194) if y >= 6 else (28, 40, 80)
        )) for center in (2, 5, 10, 13)]
        return frames, [0, 1000, 2000, 3000]
    with Image.open(path) as clip:
        count = getattr(clip, "n_frames", 1)
        if count < 4:
            raise ValueError("The animated image needs at least four frames.")
        chosen = {(count - 1) * i // 3 for i in range(4)}
        frames, timestamps = [], []
        elapsed = 0
        for index in range(count):
            clip.seek(index)
            clip.load()
            if index in chosen:
                frames.append(clip.convert("RGB").resize((SIZE, VIDEO_HEIGHT), Image.Resampling.BICUBIC).tobytes())
                timestamps.append(elapsed)
            elapsed += max(1, int(clip.info.get("duration", 100) or 100))
        return frames, timestamps


def timestamp_label(a, b):
    # Integer arithmetic makes midpoint rounding reproducible by the browser validator.
    deciseconds = (a + b + 100) // 200
    return f"<{deciseconds // 10}.{deciseconds % 10} seconds>"


def video_arguments(frames, timestamps, prompt):
    tokens = [0]
    for start in (0, 2):
        label = timestamp_label(*timestamps[start:start + 2])
        tokens.extend([*(byte + 3 for byte in label.encode("ascii")), VISION_START, VIDEO_ID, VIDEO_ID, VISION_END])
    remaining = VIDEO_CONTEXT - len(tokens)
    encoded = prompt.encode("utf-8")
    if len(encoded) > remaining:
        raise ValueError(f"Limit the prompt to {remaining} UTF-8 bytes for this clip.")
    tokens.extend(byte + 3 for byte in encoded)
    ids = torch.tensor([tokens])
    video = torch.tensor([list(frame) for frame in frames], dtype=torch.float32)
    video = (video.reshape(2, 2, VIDEO_HEIGHT, SIZE, 3).permute(0, 1, 4, 2, 3) / 127.5 - 1)
    patches = video.reshape(2, 2, 3, 1, 2, PATCH, 2, 2, PATCH).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return {"input_ids": ids, "pixel_values_videos": patches.reshape(16, 96),
            "video_grid_thw": torch.tensor([[2, 2, 4]]), "mm_token_type_ids": (ids == VIDEO_ID).int() * 2,
            "use_cache": False}


def view(tensor, line, layout, video=False):
    if video and layout in ("sequence", "tokens", "attention", "mrope"):
        value = tensor[:, 0] if layout == "mrope" else tensor
        cutoff = {"rows": VIDEO_CONTEXT, "columns": VIDEO_CONTEXT if layout != "sequence" else 16}
        result = sample(Observation(value, line, "matrix" if layout == "mrope" else layout), limits=cutoff)
        result.update(shape=list(tensor.shape), layout=layout)
        result["capture"]["file"] = "qwen3_vl" if line else None
        return result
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
    video = "video_grid_thw" in arguments
    vision_chunks = {}

    def tensor_view(tensor, line, layout):
        return view(tensor, line, layout, video)

    def save(group, key, tensor, line, layout="sequence", **extra):
        steps.append({"group": group, "id": key, **tensor_view(tensor, line, layout), **extra})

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
            if video and visual:
                chunks = vision_chunks.setdefault(group, [])
                chunks.append(weights)
                if len(chunks) == 1:
                    return eager_return
                variants = [
                    {"label": f"Group {t + 1} · H{i + 1}", **tensor_view(head, 236, "attention")}
                    for t, chunk in enumerate(chunks) for i, head in enumerate(chunk[0])
                ]
                weights = chunks[0]
                vision_chunks.pop(group)
            else:
                variants = [{"label": f"H{i + 1}", **tensor_view(head, 236, "attention")} for i, head in enumerate(weights[0])]
            save(group, group + "-attn", weights, 236, "attention", variants=variants, attention={"causal": not visual})
        return eager_return

    def placeholder_return(_frame, event, value):
        if event == "return" and value is not None:
            save("fusion", "video-mask" if video else "image-mask", value[int(video)], 1077 if video else 1069)
        return placeholder_return

    def injection_return(frame, event, value):
        nonlocal injection
        if event == "return" and value is not None:
            injection += 1
            group = f"d{injection}"
            before = before_injection.pop(group)
            variants = [{"label": label, **tensor_view(tensor, line, layout)} for label, tensor, line, layout in (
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
        extra = {}
        if video:
            pairs = args[0].reshape(2, 8, 3, 2, 16)
            extra["variants"] = [
                {"label": f"Frame {2 * group + frame + 1}", **tensor_view(patches[:, 0, frame], None, "matrix")}
                for group, patches in enumerate(pairs) for frame in range(2)
            ]
        save("image", "pixels", args[0], None, "patches", **extra)
        save("image", "video-grid" if video else "image-grid", kwargs["grid_thw"], None, "matrix")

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
        lambda _module, _args, kw: save("fusion", "fusion", kw["inputs_embeds"], 1194 if video else 1185), with_kwargs=True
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


def export(prompt, seed=42, image=None, *, video=False, clip=None):
    check_runtime(qwen, SOURCE_HASH, version=VERSION)
    if video:
        frames, timestamps = read_clip(clip)
        arguments = video_arguments(frames, timestamps, prompt)
        media = {"video": {"width": SIZE, "height": VIDEO_HEIGHT,
                           "frames": [list(frame) for frame in frames], "timestampsMs": timestamps}}
    else:
        rgb = read_image(image)
        arguments = arguments_for(rgb, prompt)
        media = {"image": {"width": SIZE, "height": SIZE, "rgb": list(rgb)}}
    steps, output = record(model_for(seed, video), arguments)
    top = output.logits[0, -1].softmax(dim=-1).topk(5)
    return {
        "format": "tensor-atlas-trace", "version": 1,
        "model": {"id": "qwen3_vl", "name": "Qwen3-VL", "reference": source_reference("qwen3_vl", version=VERSION)},
        "runtime": {
            "kind": "hf-qwen3_vl-pytorch", "engine": "PyTorch", "torchVersion": str(torch.__version__),
            "transformersVersion": VERSION, "attentionBackend": "eager", "device": "cpu", "useCache": False,
            "weights": "seeded-random", "seed": seed, "tokenizer": "utf8-bytes", "sourceSha256": SOURCE_HASH,
        },
        "inputs": {"source": prompt, **media},
        "tokens": arguments["input_ids"][0].tolist(), "steps": steps, "limits": LIMITS,
        "output": {"nextTokens": [{"id": i, "p": p} for i, p in zip(top.indices.tolist(), top.values.tolist())]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt")
    media = parser.add_mutually_exclusive_group()
    media.add_argument("--image", type=Path)
    media.add_argument("--video", action="store_true", help="Use the bundled four-frame clip")
    media.add_argument("--clip", type=Path, help="Sample four frames from an animated image")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    torch.set_num_threads(1)
    try:
        video = args.video or args.clip is not None
        prompt = args.prompt if args.prompt is not None else ("How does the dot move?" if video else "Describe the image.")
        data = export(prompt, args.seed, args.image, video=video, clip=args.clip)
        args.output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                               encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Captured {len(data['steps'])} steps in {args.output}.")


if __name__ == "__main__":
    main()
