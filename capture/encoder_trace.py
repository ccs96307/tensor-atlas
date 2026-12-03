"""Capture complete, single forwards from the pinned BERT and T5 implementations."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import torch
from transformers.models.bert import modeling_bert as bert
from transformers.models.t5 import modeling_t5 as t5

from trace_support import CONTEXT, Observation, check_runtime, make_snapshot

SOURCES = {
    "bert": (bert, "5a581f6f7b2d039ba54510c249074d368f30d097fa053e9e4ae473ac7e6a8b07"),
    "t5": (t5, "56f9a381cf359c0fb258536f5bc2a35177f000e3e6b9339a99bc07e5197059b0"),
}


def input_ids(text, before=(), after=()):
    ids = [*before, *(byte + 3 for byte in text.encode("utf-8")), *after]
    if len(ids) > CONTEXT:
        raise ValueError(f"Input exceeds {CONTEXT - len(before) - len(after)} UTF-8 bytes.")
    return torch.tensor([ids], dtype=torch.long)


def build(model_id, seed):
    check_runtime(*SOURCES[model_id])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if model_id == "bert":
            config = bert.BertConfig(vocab_size=261, hidden_size=32, intermediate_size=64,
                                     num_hidden_layers=3, num_attention_heads=4, max_position_embeddings=CONTEXT,
                                     pad_token_id=2, attn_implementation="eager")
            return bert.BertModel(config, add_pooling_layer=False).eval()
        config = t5.T5Config(vocab_size=259, d_model=32, d_ff=64, d_kv=8, num_layers=2, num_decoder_layers=2,
                             num_heads=4, decoder_start_token_id=2, eos_token_id=1, pad_token_id=2,
                             attn_implementation="eager")
        return t5.T5ForConditionalGeneration(config).eval()


def hook(cleanup, module, callback, before=False):
    register = module.register_forward_pre_hook if before else module.register_forward_hook
    cleanup.callback(register(callback).remove)


def observe(cleanup, records, module, key, line, first=False):
    def save(_module, _args, result):
        tensor = result[0] if first else result
        records[key] = Observation(tensor.detach(), line)
    hook(cleanup, module, save)


def variants(records, key, values, layout):
    views = {label: Observation(value.detach(), line, layout) for label, value, line in values}
    first = next(iter(views.values()))
    records[key] = Observation(first.tensor, first.line, layout, views)


def heads(records, key, tensor, line, layout, causal=False):
    views = {f"H{index + 1}": Observation(tensor[0, index].detach(), line, layout)
             for index in range(tensor.shape[1])}
    records[key] = Observation(tensor.detach(), line, layout, views, causal=causal)


def trace_locals(cleanup, function, on_line):
    def trace_frame(frame, event, _arg):
        if event == "line":
            on_line(frame.f_lineno, frame.f_locals)
        return trace_frame

    def trace_call(frame, event, _arg):
        return trace_frame if event == "call" and frame.f_code is function.__code__ else None

    cleanup.callback(sys.settrace, sys.gettrace())
    sys.settrace(trace_call)


def capture_bert(model, source):
    records = {"tokens": Observation(source, None, "tokens")}
    indices = {layer.attention.self: i for i, layer in enumerate(model.encoder.layer, 1)}

    def read_attention(line, values):
        if line == 260:
            i = indices[values["self"]]
            variants(records, f"e{i}-qkv", [(label, values[name], source_line) for label, name, source_line in
                     (("Q", "query_layer", 258), ("K", "key_layer", 255), ("V", "value_layer", 256))], "heads")

    with ExitStack() as cleanup, torch.inference_mode():
        observe(cleanup, records, model.embeddings.word_embeddings, "embed", 179)
        position = None

        def save_position(_module, _args, value):
            nonlocal position
            position = value

        def save_combined(_module, args):
            variants(records, "pos", [("Combined", args[0], 185), ("Position", position, 184)], "sequence")

        hook(cleanup, model.embeddings.position_embeddings, save_position)
        hook(cleanup, model.embeddings.LayerNorm, save_combined, before=True)
        observe(cleanup, records, model.embeddings.LayerNorm, "embednorm", 186)

        def attach(layer, i):
            key = f"e{i}-"
            hook(cleanup, layer.attention.self, lambda _m, _a, value:
                 heads(records, key + "attn", value[1], 302, "attention"))
            observe(cleanup, records, layer.attention.output, key + "post", 436)
            observe(cleanup, records, layer.output.dense, key + "mlp", 520)
            observe(cleanup, records, layer.output, key + "out", 522)

        for i, layer in enumerate(model.encoder.layer, 1):
            attach(layer, i)
        trace_locals(cleanup, bert.BertSelfAttention.forward, read_attention)
        output = model(input_ids=source, output_attentions=True, output_hidden_states=True)
    records["hidden"] = Observation(output.last_hidden_state, 1015)
    return output, records


def capture_t5(model, source, target):
    records = {"tokens": Observation(source, None, "tokens")}
    attention_keys = {}
    raw_bias = {}

    def read_attention(line, values):
        module = values["self"]
        base, stack, cross = attention_keys[module]
        if line == 523:
            variants(records, base + "-qkv", [(label, values[name], source_line) for label, name, source_line in
                     (("Q", "query_states", 491), ("K", "key_states", 509), ("V", "value_states", 510))], "heads")
        if line == 541 and not cross:
            raw_bias[stack] = values["position_bias"]
        if line == 552 and not cross:
            heads(records, base + "-bias", raw_bias[stack], 552, "bias")

    with ExitStack() as cleanup, torch.inference_mode():
        embed_count = 0

        def embed(_m, _args, result):
            nonlocal embed_count
            embed_count += 1
            if embed_count == 1:
                records["embed"] = Observation(result, 1001)
            else:
                records["dec-tokens"] = Observation(target, None, "tokens")
                records["dec-embed"] = Observation(result, 1001)

        hook(cleanup, model.shared, embed)

        def attach_attention(layer, base, stack, cross=False):
            module = layer.EncDecAttention if cross else layer.SelfAttention
            root = base + "-cross" if cross else base
            attention_keys[module] = (root, stack, cross)
            observe(cleanup, records, layer.layer_norm, base + ("-crossnorm" if cross else "-norm"), 631 if cross else 595)
            hook(cleanup, module, lambda _m, _a, output:
                 heads(records, root + "-attn", output[3], 555, "attention", causal=stack == "d" and not cross))
            observe(cleanup, records, layer, base + ("-crosspost" if cross else "-post"), 644 if cross else 606, first=True)

        for stack, instance in (("e", model.encoder), ("d", model.decoder)):
            for i, block in enumerate(instance.block, 1):
                key = f"{stack}{i}"
                attach_attention(block.layer[0], key, stack)
                if stack == "d":
                    attach_attention(block.layer[1], key, stack, cross=True)
                feed_forward = block.layer[-1]
                observe(cleanup, records, feed_forward.layer_norm, key + "-ffnorm", 341)
                observe(cleanup, records, feed_forward.DenseReluDense, key + "-mlp", 342)
                observe(cleanup, records, feed_forward, key + "-out", 343)
        observe(cleanup, records, model.encoder, "memory", 1771, first=True)
        observe(cleanup, records, model.decoder.final_layer_norm, "norm", 1146)
        observe(cleanup, records, model.lm_head, "head", 1821)
        trace_locals(cleanup, t5.T5Attention.forward, read_attention)
        output = model(input_ids=source, decoder_input_ids=target, use_cache=False, output_attentions=True,
                       output_hidden_states=True)
    return output, records


def export(model_id, prompt, prefix, seed):
    model = build(model_id, seed)
    if model_id == "bert":
        source = input_ids(prompt, before=(259,), after=(260,))
        result, records = capture_bert(model, source)
        title = "BERT"
    else:
        source = input_ids(prompt, after=(1,))
        result, records = capture_t5(model, source, input_ids(prefix, before=(2,)))
        title = "T5"

    def group(key):
        if key == "memory":
            return key
        if key.startswith("dec-"):
            return "decoder-input"
        if "-" in key:
            return key.partition("-")[0]
        return "input" if key in ("tokens", "embed", "pos", "embednorm") else "output"

    expected = 20 if model_id == "bert" else 47
    if len(records) != expected:
        raise RuntimeError(f"Expected {expected} observations; recorded {list(records)}.")
    return make_snapshot(model_id, title, SOURCES[model_id][1], prompt, seed, source, result, records, group,
                         decoder_prefix=prefix if model_id == "t5" else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("--prompt", default="Hello, world!")
    parser.add_argument("--prefix", default="Hi")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    torch.set_num_threads(1)
    try:
        snapshot = export(args.model, args.prompt, args.prefix, args.seed)
        args.output.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                               encoding="utf-8")
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Capture failed: {error}\n")
    print(f"Captured {len(snapshot['steps'])} steps for {args.model}.")


if __name__ == "__main__":
    main()
