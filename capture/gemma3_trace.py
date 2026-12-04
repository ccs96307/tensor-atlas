"""Record the pinned Gemma 3 multimodal model and SigLIP tower in one forward pass."""

import argparse
import json
from pathlib import Path
import sys

import torch
from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig
from transformers.models.gemma3 import modeling_gemma3 as gemma
from transformers.models.siglip import modeling_siglip as siglip

from image_inputs import SIZE, pixel_tensor, read_image
from trace_support import CONTEXT, LIMITS, Observation, check_runtime, sample, source_reference, window_tensor_view

VERSION = "5.25.1"
GEMMA_HASH = "6df259d0ed8d5341dd05d4911b276b05464a57a629b6ca3a0065eec8f12eec89"
SIGLIP_HASH = "9e24072cbd8022d386f7a4579f86e907fe97f3b58481d2987a86017324da34bb"
IMAGE_ID = 259
SLOTS = 4
DEFAULT_WINDOW = 6


def model_for(seed, window):
    vision = SiglipVisionConfig(image_size=SIZE, patch_size=4, num_attention_heads=4, hidden_size=24,
                                intermediate_size=48, num_hidden_layers=2, vision_use_head=False)
    text = Gemma3TextConfig(vocab_size=259, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=8, query_pre_attn_scalar=8,
                            max_position_embeddings=CONTEXT, sliding_window=window, use_cache=False,
                            bos_token_id=0, eos_token_id=1, pad_token_id=2)
    config = Gemma3Config(vision_config=vision, text_config=text, mm_tokens_per_image=SLOTS, image_token_index=IMAGE_ID)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Gemma3ForConditionalGeneration(config).eval()
        # The upstream constructor leaves this matrix at zero until a checkpoint loads.
        # Initialize it in the seeded demo so the image actually reaches the decoder.
        with torch.no_grad():
            model.model.multi_modal_projector.mm_input_projection_weight.normal_(std=config.initializer_range)
    model.set_attn_implementation("eager")
    return model


def arguments_for(rgb, prompt):
    encoded = prompt.encode("utf-8")
    if len(encoded) > CONTEXT - SLOTS - 1:
        raise ValueError("Limit the prompt to 35 UTF-8 bytes.")
    ids = torch.tensor([[0, *([IMAGE_ID] * SLOTS), *(byte + 3 for byte in encoded)]])
    return {"input_ids": ids, "pixel_values": pixel_tensor(rgb),
            "token_type_ids": (ids == IMAGE_ID).long(), "use_cache": False}


def tensor_view(tensor, line, layout, file):
    if layout not in ("image", "grid", "block-ids"):
        return window_tensor_view(tensor, line, layout, file)
    value = tensor[0].permute(1, 2, 0).flatten(0, 1) if layout == "grid" else tensor
    if layout == "image":
        value = tensor[0].transpose(0, 1).flatten(1)
    limits = {"rows": CONTEXT, "columns": CONTEXT} if layout == "block-ids" else LIMITS
    view = sample(Observation(value, line, "matrix"), limits=limits)
    view.update(shape=list(tensor.shape), layout=layout)
    view["capture"]["file"] = file if line else None
    return view


@torch.inference_mode()
def record(model, arguments):
    core = model.model
    vision = core.vision_tower
    language = core.language_model
    projector = core.multi_modal_projector
    steps, hooks = [], []

    def save(group, key, tensor, line, layout="sequence", file="gemma3", **extra):
        steps.append({"group": group, "id": key, **tensor_view(tensor, line, layout, file), **extra})

    def hook(module, group, key, line, layout="sequence", file="gemma3"):
        hooks.append(module.register_forward_hook(
            lambda _module, _args, value: save(group, key, value, line, layout, file)
        ))

    def attention(group, value, line, file, causal):
        variants = [{"label": f"H{i + 1}", **tensor_view(head, line, "attention", file)}
                    for i, head in enumerate(value[0])]
        save(group, group + "-attn", value, line, "attention", file, variants=variants, attention={"causal": causal})

    def read_vision_attention(group):
        return lambda _module, _args, value: attention(group, value[1], 241, "siglip", False)

    def grab_text_mask(frame, event, value):
        group = f"d{frame.f_locals['module'].layer_idx + 1}"
        if event == "line" and frame.f_lineno == 269:
            save(group, group + "-mask", frame.f_locals["attention_mask"], 269, "mask")
        elif event == "return" and value is not None:
            attention(group, value[1], 272, "gemma3", False)
        return grab_text_mask

    def at_placeholder_return(_frame, event, value):
        if event == "return" and value is not None:
            save("fusion", "image-mask", value, 788)
        return at_placeholder_return

    def at_block_return(_frame, event, value):
        if event == "return" and value is not None:
            save("fusion", "image-block", value, 678, "block-ids")
        return at_block_return

    trace_codes = {
        gemma.eager_attention_forward.__code__: grab_text_mask,
        gemma.Gemma3Model.get_placeholder_mask.__code__: at_placeholder_return,
        gemma.get_block_sequence_ids_for_mask.__code__: at_block_return,
    }

    def trace_calls(frame, _event, _value):
        callback = trace_codes.get(frame.f_code)
        if callback is not grab_text_mask and callback is not None:
            frame.f_trace_lines = False
        return callback

    ids = arguments["input_ids"]
    save("text", "tokens", ids, None, "tokens", tokens=ids[0].tolist())
    hook(language.embed_tokens, "text", "embed", 851)
    hooks.append(vision.embeddings.patch_embedding.register_forward_pre_hook(
        lambda _module, args: save("image", "pixels", args[0], None, "image")
    ))
    hook(vision.embeddings.patch_embedding, "image", "patch-embed", 178, "grid", "siglip")
    hook(vision.embeddings, "image", "vision-pos", 184, file="siglip")
    for i, layer in enumerate(vision.encoder.layers, 1):
        group = f"v{i}"
        hooks.append(layer.self_attn.register_forward_hook(read_vision_attention(group)))
        hook(layer, group, group + "-out", 354, file="siglip")
    hook(vision.post_layernorm, "projector", "vision-norm", 611, file="siglip")
    hook(projector.avg_pool, "projector", "vision-pool", 661, "grid")
    hook(projector.mm_soft_emb_norm, "projector", "project-norm", 665)
    hook(projector, "projector", "project", 667)
    hooks.append(language.register_forward_pre_hook(
        lambda _module, _args, kwargs: save("fusion", "fusion", kwargs["inputs_embeds"], 863),
        with_kwargs=True,
    ))
    for i, layer in enumerate(language.layers, 1):
        group = f"d{i}"
        hook(layer.input_layernorm, group, group + "-norm", 384)
        hook(layer.post_attention_layernorm, group, group + "-attn-norm", 394)
        hook(layer.pre_feedforward_layernorm, group, group + "-ffnorm", 398)
        hook(layer.mlp, group, group + "-mlp", 399)
        hook(layer, group, group + "-out", 401)
    hook(language.norm, "output", "norm", 546)
    hook(model.lm_head, "output", "head", 997)

    previous = sys.gettrace()
    try:
        sys.settrace(trace_calls)
        output = model(**arguments)
    finally:
        sys.settrace(previous)
        for handle in hooks:
            handle.remove()
    return steps, output


def export(prompt, seed=42, window=DEFAULT_WINDOW, image=None):
    check_runtime(gemma, GEMMA_HASH, version=VERSION)
    check_runtime(siglip, SIGLIP_HASH, version=VERSION)
    if not 1 <= window <= CONTEXT:
        raise ValueError(f"Window must be between 1 and {CONTEXT}.")
    rgb = read_image(image)
    arguments = arguments_for(rgb, prompt)
    model = model_for(seed, window)
    steps, output = record(model, arguments)
    ranked = output.logits[0, -1].softmax(dim=-1).topk(5)
    return {
        "format": "tensor-atlas-trace", "version": 1,
        "model": {"id": "gemma3", "name": "Gemma 3", "reference": source_reference("gemma3", version=VERSION)},
        "runtime": {
            "kind": "hf-gemma3-pytorch", "engine": "PyTorch", "torchVersion": str(torch.__version__),
            "transformersVersion": VERSION, "attentionBackend": "eager", "device": "cpu", "useCache": False,
            "weights": "seeded-random", "seed": seed, "tokenizer": "utf8-bytes",
            "sourceSha256": GEMMA_HASH, "visionSourceSha256": SIGLIP_HASH,
        },
        "inputs": {"source": prompt, "slidingWindow": window, "layerTypes": model.config.text_config.layer_types,
                   "image": {"width": SIZE, "height": SIZE, "rgb": list(rgb)}},
        "tokens": arguments["input_ids"][0].tolist(), "steps": steps, "limits": LIMITS,
        "output": {"nextTokens": [{"id": i, "p": p} for i, p in zip(ranked.indices.tolist(), ranked.values.tolist())]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="What is in the image?")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    torch.set_num_threads(1)
    try:
        snapshot = export(args.prompt, args.seed, args.window, args.image)
        args.output.write_text(json.dumps(snapshot, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n",
                               encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Captured {len(snapshot['steps'])} steps in {args.output}.")


if __name__ == "__main__":
    main()
