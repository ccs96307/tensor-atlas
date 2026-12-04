"""Record one multimodal forward of the pinned Hugging Face Kimi K2.5 model."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image
import torch
from transformers import DeepseekV3Config, Kimi_K25Config, Kimi_K25ForConditionalGeneration, Kimi_K25VisionConfig
from transformers import cache_utils
from transformers.models.deepseek_v3 import modeling_deepseek_v3 as text
from transformers.models.kimi_k25 import modeling_kimi_k25 as kimi

from trace_support import LIMITS, Observation, check_runtime, sample, source_reference

VERSION = "5.25.1"
KIMI_HASH = "855a1ffa5ee8c44708dde8b8e8d6d7f3e33b229dec4897506d450f18dfe502e3"
TEXT_HASH = "5d7d49e04ff97409400f186879f3464beb6bd2c5a4a562426ebb6e142a331a2e"
CACHE_HASH = "3b3a1f2bcddf9c1a125ead1e6c75b374787a1d0a06e681c3900a8a9551a24e27"
MAX_DECODE_STEPS = 4
CACHE_LIMITS = {"rows": 44, "columns": 44}
SIZE = 16
PATCH = 4
IMAGE_ID = 259
VIDEO_ID = 260
VIDEO_HEIGHT = 8
FRAMES = 3


def model_for(seed, frames=1):
    text_config = DeepseekV3Config(
        vocab_size=260, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        n_shared_experts=1, n_routed_experts=4, n_group=1, topk_group=1, num_experts_per_tok=2,
        first_k_dense_replace=1, kv_lora_rank=8, q_lora_rank=12, qk_rope_head_dim=4,
        qk_nope_head_dim=4, v_head_dim=8, routed_scaling_factor=2.827, pad_token_id=2,
    )
    vision_config = Kimi_K25VisionConfig(
        patch_size=PATCH, pos_emb_height=4, pos_emb_width=4, pos_emb_time=frames,
        num_attention_heads=4, num_hidden_layers=2, hidden_size=32, intermediate_size=64,
    )
    config = Kimi_K25Config(
        text_config=text_config, vision_config=vision_config, image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID, projection_hidden_size=32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Kimi_K25ForConditionalGeneration(config).eval()
    model.set_attn_implementation("eager")
    return model


def input_image(path):
    if path is not None:
        with Image.open(path) as image:
            return image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC).tobytes()
    # A high-contrast still life that makes the original patch boundaries visible.
    return bytes(channel for y in range(SIZE) for x in range(SIZE) for channel in (
        (252, 203, 113) if (x - 10) ** 2 + (y - 5) ** 2 <= 10 else
        (197, 135, 244) if y >= 13 - x // 2 else
        (95, 193, 211) if y >= 9 + x // 3 else (38, 27, 78)
    ))


def video_frames(path):
    if path is not None:
        with Image.open(path) as clip:
            count = getattr(clip, "n_frames", 1)
            if count < FRAMES:
                raise ValueError("The animated image needs at least 3 frames.")
            frames = []
            for index in (0, (count - 1) // 2, count - 1):
                clip.seek(index)
                frames.append(clip.convert("RGB").resize((SIZE, VIDEO_HEIGHT), Image.Resampling.BICUBIC).tobytes())
            return frames
    return [bytes(channel for y in range(VIDEO_HEIGHT) for x in range(SIZE) for channel in (
        (250, 212, 129) if (x - center) ** 2 + (y - 2) ** 2 <= 4 else
        (76, 154, 172) if y >= 5 + (x % 4) // 2 else (37, 26, 71)
    )) for center in (3, 8, 13)]


def inputs_for(rgb, prompt):
    return media_inputs([rgb], SIZE, prompt, video=False)


def media_inputs(frames, height, prompt, *, video):
    rows, cols = height // PATCH, SIZE // PATCH
    slots = (rows // 2) * (cols // 2)
    limit = 39 - slots
    prompt_bytes = prompt.encode("utf-8")
    if len(prompt_bytes) > limit:
        raise ValueError(f"Limit the prompt to {limit} UTF-8 bytes.")
    token = VIDEO_ID if video else IMAGE_ID
    ids = torch.tensor([[0, *([token] * slots), *(byte + 3 for byte in prompt_bytes)]])
    grid = torch.tensor([[len(frames), rows, cols]])
    pixels = torch.tensor([list(frame) for frame in frames], dtype=torch.float32).view(-1, height, SIZE, 3) / 127.5 - 1
    patches = pixels.permute(0, 3, 1, 2).unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)
    pixel_key, grid_key = ("pixel_values_videos", "video_grid_thw") if video else ("pixel_values", "image_grid_thw")
    return {"input_ids": ids, pixel_key: patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, PATCH, PATCH),
            grid_key: grid, "use_cache": False}


def tensor_view(tensor, line, layout, file, limits=LIMITS):
    flattened = tensor
    if layout == "cache":
        flattened = tensor[0, 0]
    elif layout in ("patches", "merged"):
        flattened = tensor.flatten(1)
    elif layout == "frame-grid":
        flattened = tensor.reshape(FRAMES, -1)
    sampled_layout = "matrix" if layout in ("cache", "patches", "merged", "frame-grid") else layout
    view = sample(Observation(flattened, line, sampled_layout), limits=limits)
    view.update(shape=list(tensor.shape), layout=layout)
    view["capture"]["file"] = file
    return view


@torch.inference_mode()
def record(model, arguments):
    core = model.model
    vision = core.vision_tower
    language = core.language_model
    steps = []
    handles = []
    callbacks = {}
    cached = arguments.get("use_cache", False)
    decoding = arguments.get("cache") is not None
    video = "video_grid_thw" in arguments
    media = "video" if video else "image"

    def frame_views(value, line, layout, file):
        return [{"label": f"Frame {i + 1}", **tensor_view(frame, line, layout, file)}
                for i, frame in enumerate(value.chunk(FRAMES))]

    def merge_views(value, line, layout, file):
        return [{"label": f"Offset {i}", **tensor_view(patch, line, "matrix", file)}
                for i, patch in enumerate(value.unbind(dim=1))]

    def save(group, key, value, line, layout="sequence", file="kimi", *, limits=LIMITS, **extra):
        steps.append({"id": key, "group": group, **tensor_view(value, line, layout, file, limits), **extra})

    def hook(module, group, key, line, layout="sequence", file="kimi", pick=lambda output: output, views=None):
        def observe(_module, _args, output):
            value = pick(output)
            extra = {"variants": views(value, line, layout, file)} if video and views else {}
            save(group, key, value, line, layout, file, **extra)
        handles.append(module.register_forward_hook(observe))

    def attention(module, group, function, line, file, causal):
        limits = LIMITS
        if video and not causal:
            limits = {"rows": 24, "columns": 24}
        elif decoding and causal:
            limits = CACHE_LIMITS

        def observe(weights):
            variants = [{"label": f"H{i + 1}", **tensor_view(head, line, "attention", file, limits)}
                        for i, head in enumerate(weights[0])]
            save(group, group + "-attn", weights, line, "attention", file,
                 variants=variants, attention={"causal": causal}, limits=limits)
        callbacks.setdefault(function.__code__, {})[module] = observe

    def hook_router(_module, _args, output):
        logits, weights, indices = output
        routes = [[{"id": expert, "weight": weight} for expert, weight in zip(row_ids, row_weights)]
                  for row_ids, row_weights in zip(indices.tolist(), weights.tolist())]
        save("d2", "d2-router", logits, 134, "matrix", "text", routes=routes,
             variants=[{"label": "Logits", **tensor_view(logits, 134, "matrix", "text")},
                       {"label": "Expert IDs", **tensor_view(indices, 151, "matrix", "text")},
                       {"label": "Scaled weights", **tensor_view(weights, 156, "matrix", "text")}])

    def read_placeholder(value):
        save("fusion", media + "-mask", value[int(video)], 643 if video else 635)

    def read_temporal_merge(value):
        destinations, weights, _ = value
        save("projector", "merge-index", destinations, 470, "frame-grid")
        save("projector", "frame-weight", weights, 473, "frame-grid")

    def save_cache(group, suffix, states, line, file, rotary_line=None):
        variants = [
            {"label": label, **tensor_view(value, source_line, "cache", file, CACHE_LIMITS)}
            for label, value, source_line in zip(
                ("KV latent", "Rotary key"), states, (line, rotary_line or line), strict=True
            )
        ]
        save(group, group + suffix, states[0], line, "cache", file, limits=CACHE_LIMITS, variants=variants)

    def observe_cache_update(frame):
        local = frame.f_locals
        cache_layer = local["self"].layers[local["layer_idx"]]
        if type(cache_layer) is not cache_utils.DynamicLayer:
            raise RuntimeError("The Kimi cache trace requires the pinned upstream DynamicLayer.")
        group = f'd{local["layer_idx"] + 1}'
        if cache_layer.is_initialized:
            save_cache(group, "-cache-read", (cache_layer.keys, cache_layer.values), 136, "cache", 137)
        save_cache(group, "-cache-write", (local["key_states"], local["value_states"]), 136, "cache", 137)

    def observe_expansion(frame):
        local = frame.f_locals
        group = f'd{local["self"].layer_idx + 1}'
        save_cache(group, "-cache-reuse", (local["kv_nope"], local["k_rot"]), 448, "text")

    def observe_returns(frame, _event, _arg):
        if cached and frame.f_code is cache_utils.Cache.update.__code__:
            observe_cache_update(frame)
            return None
        if cached and frame.f_code is text.DeepseekV3Attention.expand_kv.__code__:
            observe_expansion(frame)
            return None
        if frame.f_code is kimi.Kimi_K25Model.get_placeholder_mask.__code__:
            callback = read_placeholder
        elif video and frame.f_code is kimi.get_vision_temporal_merge_index.__code__:
            callback = read_temporal_merge
        else:
            observers = callbacks.get(frame.f_code)
            observer = observers.get(frame.f_locals.get("module")) if observers else None
            if observer is None:
                return None
            def callback(value):
                observer(value[1])

        def at_return(_frame, local_event, value):
            if local_event == "return" and value is not None:
                callback(value)
        return at_return

    ids = arguments["input_ids"]
    save("text", "tokens", ids, None, "tokens", None, tokens=ids[0].tolist())
    hook(language.embed_tokens, "text", "embed", 678)
    def observe_vision_inputs(_module, args, kwargs):
        variants = {"variants": frame_views(args[0], None, "patches", None)} if video else {}
        save("image", "pixels", args[0], None, "patches", None, **variants)
        save("image", media + "-grid", kwargs["grid_thw"], None, "matrix", None)

    handles.append(vision.register_forward_pre_hook(observe_vision_inputs, with_kwargs=True))
    hook(vision.patch_embed, "image", "patch-embed", 154, "matrix")
    for index, block in enumerate(vision.layers, 1):
        group = f"v{index}"
        attention(block.attn, group, kimi.eager_attention_forward, 279, "kimi", False)
        hook(block, group, group + "-out", 395, "matrix")
    hook(vision.final_layernorm, "projector", "vision-norm", 537, "matrix", views=frame_views)
    hook(vision, "projector", "vision-merge", 538, "merged", pick=lambda out: out.pooler_output, views=merge_views)
    hook(core.mm_projector, "projector", "project", 563, "merged")
    if not decoding:
        handles.append(language.register_forward_pre_hook(
            lambda _m, _args, kw: save("fusion", "fusion", kw["inputs_embeds"], 707 if video else 698), with_kwargs=True,
        ))
    if cached:
        handles.append(language.rotary_emb.register_forward_pre_hook(
            lambda _m, args: save("d1", "positions", args[1], 590, "matrix", "text", limits=CACHE_LIMITS),
        ))
    for index, block in enumerate(language.layers, 1):
        group = f"d{index}"
        hook(block.self_attn.kv_a_proj_with_mqa, group, group + "-kv", 429, file="text")
        attention(block.self_attn, group, text.eager_attention_forward, 253, "text", True)
        if index == 2:
            handles.append(block.mlp.gate.register_forward_hook(hook_router))
        hook(block.mlp, group, group + "-mlp", 513 if index == 1 else 220, file="text")
        hook(block, group, group + "-out", 514, file="text")
    hook(language.norm, "output", "norm", 617, file="text")
    hook(model.lm_head, "output", "head", 838)
    previous_trace = sys.gettrace()
    try:
        sys.settrace(observe_returns)
        output = model(**arguments)
    finally:
        sys.settrace(previous_trace)
        for handle in handles:
            handle.remove()
    return steps, output


def rankings(output):
    ranked = torch.softmax(output.logits[0, -1], dim=-1).topk(5)
    return [{"id": i, "p": p} for i, p in zip(ranked.indices.tolist(), ranked.values.tolist())]


def capture_generation(model, steps, output, count):
    rounds = []
    for index in range(count + 1):
        length = output.cache.get_seq_length()
        next_tokens = rankings(output)
        rounds.append({"cacheLength": length, "nextTokens": next_tokens})
        if index == count:
            break
        token = next_tokens[0]["id"]
        incremental, output = record(model, {
            "input_ids": torch.tensor([[token]], dtype=torch.long),
            "cache": output.cache, "use_cache": True,
        })
        for step in incremental:
            step["id"] = f"decode-{index + 1}-" + step["id"]
        steps.extend(incremental)
    return {"rounds": rounds}


def export(prompt, seed=42, image=None, *, video=False, clip=None, decode_steps=0):
    check_runtime(kimi, KIMI_HASH, version=VERSION)
    check_runtime(text, TEXT_HASH, version=VERSION)
    if not 0 <= decode_steps <= MAX_DECODE_STEPS:
        raise ValueError(f"Decode steps must be between 0 and {MAX_DECODE_STEPS}.")
    if decode_steps:
        check_runtime(cache_utils, CACHE_HASH, version=VERSION)
    if video:
        frames = video_frames(clip)
        arguments = media_inputs(frames, VIDEO_HEIGHT, prompt, video=True)
        media = {"video": {"width": SIZE, "height": VIDEO_HEIGHT, "frames": [list(frame) for frame in frames]}}
    else:
        rgb = input_image(image)
        arguments = inputs_for(rgb, prompt)
        media = {"image": {"width": SIZE, "height": SIZE, "rgb": list(rgb)}}
    model = model_for(seed, FRAMES if video else 1)
    arguments["use_cache"] = bool(decode_steps)
    steps, output = record(model, arguments)
    generation = capture_generation(model, steps, output, decode_steps) if decode_steps else None
    return {
        "format": "tensor-atlas-trace", "version": 1,
        "model": {"id": "kimi_k25", "name": "Kimi K2.5", "reference": source_reference("kimi_k25", version=VERSION)},
        "runtime": {
            "kind": "hf-kimi_k25-pytorch", "engine": "PyTorch", "torchVersion": str(torch.__version__),
            "transformersVersion": VERSION, "attentionBackend": "eager", "device": "cpu",
            "weights": "seeded-random", "seed": seed, "tokenizer": "utf8-bytes", "useCache": bool(decode_steps),
            **({"cacheSourceSha256": CACHE_HASH} if decode_steps else {}),
            "sourceSha256": KIMI_HASH, "textSourceSha256": TEXT_HASH,
        },
        "inputs": {"source": prompt, **media},
        "tokens": arguments["input_ids"][0].tolist(),
        "output": {"nextTokens": generation["rounds"][-1]["nextTokens"] if generation else rankings(output)},
        **({"generation": generation} if generation else {}),
        "limits": LIMITS, "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt")
    media = parser.add_mutually_exclusive_group()
    media.add_argument("--image", type=Path)
    media.add_argument("--video", action="store_true", help="Use the built-in three-frame clip")
    media.add_argument("--clip", type=Path, help="Use the first, middle and last frames of an animated image")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--decode-steps", type=int, default=0, help="Record 1 to 4 additional greedy steps using the cache")
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    torch.set_num_threads(1)
    video = args.video or args.clip is not None
    default_prompt = "How does the dot move?" if video else "What is in this image?"
    prompt = args.prompt if args.prompt is not None else default_prompt
    try:
        snapshot = export(prompt, args.seed, args.image, video=video, clip=args.clip, decode_steps=args.decode_steps)
        args.output.write_text(json.dumps(snapshot, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Captured {len(snapshot['steps'])} steps in {args.output}.")


if __name__ == "__main__":
    main()
