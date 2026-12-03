# Tensor Atlas

[Open the explorer](https://ccs96307.github.io/tensor-atlas/) · [Roadmap and TODO list](ROADMAP.md)

Tensor Atlas lets you inspect a Transformer forward pass in your browser. Start with the original Transformer as a baseline, then compare how different architecture families handle input, positions, attention, and output.

| Architecture | Family | What to inspect |
| --- | --- | --- |
| [Transformer](https://ccs96307.github.io/tensor-atlas/?model=transformer) | Encoder–decoder | Sinusoidal positions, post-LayerNorm, and encoder memory feeding cross-attention |
| [Llama](https://ccs96307.github.io/tensor-atlas/?model=llama) | Dense decoder | RMSNorm, RoPE, grouped-query attention, and SwiGLU |
| [GPT-2](https://ccs96307.github.io/tensor-atlas/?model=gpt2) | Dense decoder | Learned absolute positions, causal self-attention, and GELU |
| [BERT](https://ccs96307.github.io/tensor-atlas/?model=bert) | Encoder only | Bidirectional self-attention and contextual hidden states |
| [T5](https://ccs96307.github.io/tensor-atlas/?model=t5) | Encoder–decoder | Bucketed relative position bias and cross-attention |
| [Mixtral](https://ccs96307.github.io/tensor-atlas/?model=mixtral) | Sparse MoE decoder | Per-token expert selection, routing weights, and combined expert output |

Click **Run forward pass** to recompute the trace. Use **Model map** to follow the run across modules and **Operations** to inspect an individual tensor. An operation link opens the same model and tensor variant with sample inputs. Use **Export trace** to save a versioned JSON snapshot, including the executed inputs. **Import trace** reopens a compatible browser snapshot and labels sampled values. The original Transformer and T5 have independent source text and decoder-prefix inputs. BERT exposes contextual vectors. Models with language-model heads expose next-token probabilities.

## Run locally

From the project directory, start a static server:

```sh
python3 -m http.server 8000 --directory dist
```

Open http://localhost:8000. No dependencies or model downloads are required.

## How the demos run

The miniature browser models use deterministic random weights and a UTF-8 byte tokenizer. Tensor values, attention probabilities, and expert selections come from each browser forward pass. These are educational implementations with reduced dimensions and layer counts. They omit trained checkpoints and the production tokenizers, inference kernels, and caching. The inspector points to the original Transformer paper or the corresponding Hugging Face Transformers v4.53.3 implementation.

## Capture an upstream Llama forward pass

Open the [bundled PyTorch example](https://ccs96307.github.io/tensor-atlas/?model=llama&example=llama-pytorch#explorer) to replay a recorded run. To record your own prompt, create a Python 3.12 environment and install the pinned dependencies. For a Linux CPU environment, use:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r capture/requirements.txt
python capture/llama_trace.py --prompt "Hello, Llama!" --output llama-trace.json
```

On GitHub Pages, choose **Import trace**, select `llama-trace.json`, and click **Replay PyTorch trace**. The page replays captured values locally. **Return to browser demo** switches to the JavaScript implementation.

The capture tool verifies the SHA-256 of the installed Hugging Face `modeling_llama.py` against v4.53.3 and calls the upstream `LlamaForCausalLM` once. Hooks record module tensors, and scoped Python tracing observes Q/K/V immediately before and after the upstream RoPE operation. The JSON preserves the original shapes, dtypes, input IDs, output top-k, and source lines. Tensor previews contain the first 12 rows and 16 columns of each display view. Head views display one token per row and concatenate head channels into columns.

The 4-layer model uses seeded random parameters, CPU eager attention, and UTF-8 byte IDs. No checkpoint download is required. Up to 39 UTF-8 bytes are accepted. For verification and fixture regeneration:

```sh
python -m unittest discover -s capture
python capture/llama_trace.py --output dist/llama-pytorch-example.json
node --test
```

## Add an architecture

- Register the model, family, and reference in `dist/models.mjs`. Assign each trace step a stable operation ID and a visible group.
- Reuse the numerical operations in `dist/transformer.mjs` where they match the architecture. The Llama demo retains its original runner in `dist/llama.mjs`.
- The runner returns token IDs and a trace keyed by operation ID. Entries carry rows and tensor shapes, with optional attention heads, variants, or expert selections.
- Run `node --test` to check model coverage, causal and bidirectional attention, cross-attention, and expert routing.

## License

Apache License 2.0. See [LICENSE](LICENSE).
