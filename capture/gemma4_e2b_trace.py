"""Capture one text-only Google Gemma 4 E2B IT forward. No generated weights."""
import argparse
import hashlib
import json
import sys
import inspect
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from transformers.models.gemma4 import modeling_gemma4 as hf

REV = "4adf15748de9e1a0097b6274cee9c15836c41c37"
SOURCE = "7d8c58145f97c7b57817bed4cf45a49c2e46e3e710795b2cd6f7b7a699e46fdc"
WEIGHTS = "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550"


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected revision: {path}")


def view(x, line, layout="sequence"):
    if layout == "heads":
        matrix = x.transpose(1, 2).flatten(2)[0]
    elif layout == "attention":
        matrix = x
    elif layout == "tokens":
        matrix = x
    else:
        matrix = x.flatten(2)[0]
    rows, cols = matrix.shape
    return dict(shape=list(x.shape), dtype=str(x.dtype).split(".")[-1], layout=layout,
                storedView=[rows, cols], values=matrix[:12, :16].tolist(),
                truncated=rows > 12 or cols > 16,
                capture=dict(kind="upstream" if line else "input", line=line, file="gemma4" if line else None))


@torch.inference_mode()
def record(model, ids):
    text = model.model.language_model
    data, banks, sources, scalars = {}, {}, [], []
    handles = []
    # This second pass is not the source of any preview; it checks hook transparency.
    baseline = model(input_ids=ids, use_cache=False).logits.clone()

    def put(key, x, line, layout="sequence"):
        if key in data:
            raise ValueError(f"Repeated capture: {key}")
        data[key] = dict(id=key, group=key.split("-")[0] if key.startswith("d") else
                         "output" if key in ("norm", "head") else "input", **view(x, line, layout))

    put("tokens", ids, None, "tokens")
    data["tokens"]["tokens"] = ids[0].tolist()
    for module, key, line in [(text.embed_tokens, "embed", 1624), (text.norm, "norm", 1697)]:
        handles.append(module.register_forward_hook(lambda m, a, y, k=key, l=line: put(k, y, l)))

    # Observe super().forward before the subclass multiplies by sqrt(width).
    def embedding(frame, event, value):
        if event == "return":
            table = frame.f_locals["self"]
            if table is text.embed_tokens:
                put("raw", value, 1432)
            if table is text.embed_tokens_per_layer:
                for j, slot in enumerate(value.unflatten(-1, (35, -1)).unbind(2)):
                    put(f"d{j+1}-raw", slot, 1432)
        return embedding

    prepared = []

    def prepare(frame, event, value):
        if event == "return":
            loc = frame.f_locals
            prepared.append(value.clone())
            torch.testing.assert_close(value, (loc["per_layer_projection"] + loc["per_layer_inputs"]) *
                                       text.per_layer_input_scale, rtol=0, atol=0)
            for key, tensor, line in [("lookup", loc["per_layer_inputs"], 1745),
                                      ("context", loc["per_layer_projection"], 1779), ("ple", value, 1784)]:
                for j in range(35):
                    put(f"d{j+1}-{key}", tensor[:, :, j], line)
        return prepare

    def attention(frame, event, value):
        if event == "line" and frame.f_lineno == 1249:
            loc = frame.f_locals
            module = loc["self"]
            n = module.layer_idx + 1
            key, val = loc["key_states"], loc["value_states"]
            if module.is_kv_shared_layer:
                source, k, v = banks[module.layer_type]
                if key is not k or val is not v:
                    raise RuntimeError("K/V objects were not reused")
            else:
                source = n
                if module.store_full_length_kv:
                    banks[module.layer_type] = n, key, val
            sources.append(source)
            put(f"d{n}-q", loc["query_states"], 1208, "heads")
            put(f"d{n}-k", key, 1214 if source != n else 1222, "heads")
            put(f"d{n}-v", val, 1214 if source != n else 1225, "heads")
        if event == "return":
            n = frame.f_locals["self"].layer_idx + 1
            weights = value[1][0]
            put(f"d{n}-attn", weights[0], 830, "attention")
            data[f"d{n}-attn"].update(attention={"causal": True}, variants=[
                dict(label=f"H{i+1}", **view(w, 830, "attention")) for i, w in enumerate(weights)])
        return attention

    points = {1387: ("attention", 1385), 1408: ("ffn", 1406), 1411: ("gate", 1410),
              1412: ("act", 1411), 1413: ("product", 1412), 1414: ("project", 1413),
              1415: ("update", 1414), 1417: ("sum", 1415), 1418: ("out", 1417)}

    def decoder(frame, event, value):
        if event == "line" and frame.f_lineno in points:
            loc = frame.f_locals
            n = loc["self"].self_attn.layer_idx + 1
            name, line = points[frame.f_lineno]
            x = loc["hidden_states"]
            if name == "attention":
                put(f"d{n}-slice", loc["per_layer_input"], 1684)
                torch.testing.assert_close(loc["per_layer_input"], prepared[0][:, :, n - 1], rtol=0, atol=0)
            if name == "act":
                saved[:] = [x.clone()]
            if name == "product":
                torch.testing.assert_close(x, saved[0] * loc["per_layer_input"], rtol=0, atol=0)
            if name == "sum":
                torch.testing.assert_close(x, loc["residual"] + saved[0], rtol=0, atol=0)
            if name == "update":
                saved[:] = [x.clone()]
            if name == "out":
                scalars.append(loc["self"].layer_scalar.item())
            put(f"d{n}-{name}", x, line)
        return decoder

    saved = []
    callbacks = {torch.nn.Embedding.forward.__code__: embedding,
                 hf.Gemma4TextModel.project_per_layer_inputs.__code__: prepare,
                 inspect.unwrap(hf.Gemma4TextAttention.forward).__code__: attention,
                 inspect.unwrap(hf.Gemma4TextDecoderLayer.forward).__code__: decoder}

    def dispatch(frame, event, value):
        return callbacks.get(frame.f_code)

    # The tracer is intentionally restricted to the pinned implementation's code objects.
    previous = sys.gettrace()
    try:
        sys.settrace(dispatch)
        logits = model(input_ids=ids, use_cache=False).logits
    finally:
        sys.settrace(previous)
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(logits, baseline, rtol=0, atol=0)
    put("head", logits, 2697)
    if sources != [i if i <= 15 else 15 if i % 5 == 0 else 14 for i in range(1, 36)]:
        raise RuntimeError("Unexpected shared K/V routing")
    order = ["tokens", "raw", "embed"]
    for i in range(1, 36):
        order.extend(f"d{i}-{k}" for k in
                     "raw lookup context ple slice q k v attn attention ffn gate act product project update sum out".split())
    order.extend(["norm", "head"])
    probs, indices = logits[0, -1].softmax(-1).topk(5)
    return [data[k] for k in order], sources, scalars, [
        dict(id=i, p=p) for i, p in zip(indices.tolist(), probs.tolist(), strict=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="Edge AI")
    parser.add_argument("--output", type=Path, default=Path("dist/gemma4-pytorch-example.json"))
    args = parser.parse_args()
    root = args.checkpoint
    verify(Path(hf.__file__), SOURCE)
    verify(root / "config.json", "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330")
    verify(root / "tokenizer.json", "ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = [2, *tokenizer.encode(args.prompt, add_special_tokens=False).ids]
    if len(ids) > 12 or len(args.prompt.encode()) > 255:
        parser.error("At most 12 tokens including BOS and 255 prompt bytes")
    if torch.__version__.split("+")[0] != "2.7.1" or transformers.__version__ != "5.25.1":
        raise RuntimeError("Install capture/requirements-gemma4.txt")
    verify(root / "model.safetensors", WEIGHTS)
    torch.set_num_threads(4)
    model, info = hf.Gemma4ForConditionalGeneration.from_pretrained(
        root, local_files_only=True, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(str(info)[:1000])
    steps, sources, scalars, top = record(model.eval(), torch.tensor([ids]))
    snapshot = dict(format="tensor-atlas-trace", version=1,
                    model=dict(id="gemma4", name="Gemma 4 E2B", reference="https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/models/gemma4/modeling_gemma4.py"),
                    runtime=dict(kind="hf-gemma4-pytorch", engine="PyTorch", torchVersion=torch.__version__,
                                 transformersVersion=transformers.__version__, attentionBackend="eager", device="cpu",
                                 useCache=False, weights="pretrained", tokenizer="gemma4", sourceSha256=SOURCE,
                                 revision=REV, checkpointSha256=WEIGHTS, checkpoint="google/gemma-4-E2B-it"),
                    inputs=dict(source=args.prompt, embedScale=model.model.language_model.embed_tokens.embed_scale.item(),
                                kvSources=sources, layerScalars=scalars,
                                tokenLabels=[tokenizer.id_to_token(i) for i in ids]),
                    tokens=ids, steps=steps, output=dict(nextTokens=top))
    payload = json.dumps(snapshot, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > 4 * 1024**2:
        raise ValueError("Trace too large")
    args.output.write_bytes(payload)
    print(len(steps), "steps; 20 shared K/V pairs verified by object identity; logits identical", top)


if __name__ == "__main__":
    main()
