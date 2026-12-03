# Tensor Atlas

Tensor Atlas is an interactive model architecture explorer. The first model is a miniature Llama decoder. Enter a prompt, run a forward pass, and scrub through the operations that produced its next-token distribution.

## Run locally

Requires Python 3 for the static server. From the project directory:

```sh
python3 -m http.server 8000 --directory dist
```

Open http://localhost:8000. No model download or backend is required. The static site can also be served from a GitHub Pages subpath.

## What this version runs

The browser executes a small JavaScript implementation of the Llama decoder using deterministic random weights, a UTF-8 byte tokenizer and a 40-position context including the beginning-of-sequence token. The trace contains runtime values for RMSNorm, Q/K/V projections, RoPE, causal grouped-query attention, the two residual additions, SwiGLU and the language model head. Output probabilities illustrate the computation.

Inspector source links refer to the corresponding operations in [Hugging Face Transformers v4.53.3](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/llama/modeling_llama.py). Trained weights, the Llama tokenizer and KV-cache decoding are outside the current release.

## Source layout

- `dist/llama.mjs` implements the tokenizer and numerical forward pass. The runner returns token IDs, ranked next-token probabilities and a trace keyed by operation ID.
- `dist/app.mjs` describes the model hierarchy and maps operation IDs to visual nodes, inspector views and reference source lines.
- `dist/index.html` and `dist/style.css` define the explorer layout.

When adding an architecture, keep the operation IDs consistent between the runner and diagram. Each trace entry carries its tensor dimensions and rows. It can also carry named tensor variants such as Q/K/V or attention heads. The explorer currently selects a single Llama architecture. A second model will need its own runner and operation catalog.

## License

Apache License 2.0. See [LICENSE](LICENSE).
