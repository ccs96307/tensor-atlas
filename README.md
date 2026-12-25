# Tensor Atlas

[Open the explorer](https://ccs96307.github.io/tensor-atlas/) · [Roadmap and TODO list](ROADMAP.md)

Tensor Atlas lets you inspect a Transformer forward pass in your browser. Start with the original Transformer as a baseline, then compare how different architecture families handle input, positions, attention, and output.

| Recorded architecture | Forward trace | Architecture feature |
| --- | --- | --- |
| [Qwen2 / 2.5 text](https://ccs96307.github.io/tensor-atlas/?model=qwen2&example=qwen2-pytorch#explorer) | 20 steps | Biased Q/K/V projections, rotary embedding, grouped-query attention |
| [Qwen3](https://ccs96307.github.io/tensor-atlas/?model=qwen3&example=qwen3-pytorch#explorer) | 20 steps | Q/K RMSNorm, rotary embedding, and grouped-query attention |
| [Qwen3-VL image + text](https://ccs96307.github.io/tensor-atlas/?model=qwen3_vl&example=qwen3_vl-pytorch#explorer) | 40 steps | Conv3d patch embedding, multimodal RoPE, and DeepStack |
| [Qwen3-VL video + text](https://ccs96307.github.io/tensor-atlas/?model=qwen3_vl&example=qwen3_vl-video-pytorch#explorer) | 40 steps | Two-frame patch groups, timestamp text, M-RoPE, and DeepStack |
| [Gemma 4 E2B IT](https://ccs96307.github.io/tensor-atlas/?model=gemma4&example=gemma4-pytorch#explorer) | 635 steps | Pretrained text decoder · 35 layers, token / PLE tables, gated residual injection, shared KV |
| [Gemma 3 image + text](https://ccs96307.github.io/tensor-atlas/?model=gemma3&example=gemma3-pytorch#explorer) | 60 steps | SigLIP, average-pool projector, image blocks and local/global attention |
| [Gemma 2](https://ccs96307.github.io/tensor-atlas/?model=gemma2&example=gemma2-pytorch#explorer) | 57 steps | Alternating local and global causal masks, attention and vocabulary soft caps |
| [Mistral](https://ccs96307.github.io/tensor-atlas/?model=mistral&example=mistral-pytorch#explorer) | 34 steps | Grouped-query attention and explicit sliding-window masks |
| [Vision Transformer (ViT)](https://ccs96307.github.io/tensor-atlas/?model=vit&example=vit-pytorch#explorer) | 42 steps | RGB patches, full bidirectional attention, and CLS classification |
| [Kimi K2.5 image + text](https://ccs96307.github.io/tensor-atlas/?model=kimi_k25&example=kimi_k25-pytorch#explorer) | 25 steps | Vision attention, 2 × 2 patch merge, image–text fusion, MLA and MoE |
| [Kimi K2.5 video + text](https://ccs96307.github.io/tensor-atlas/?model=kimi_k25&example=kimi_k25-video-pytorch#explorer) | 27 steps | Cross-frame attention, temporal scatter and pooling, video–text fusion |
| [Kimi K2 text](https://ccs96307.github.io/tensor-atlas/?model=kimi_k2&example=kimi_k2-pytorch#explorer) | 22 steps | Compressed KV, multi-head latent attention, routed and shared experts |
| [GLM-4](https://ccs96307.github.io/tensor-atlas/?model=glm&example=glm-pytorch#explorer) | 20 steps | Partial rotary embedding and grouped-query attention |

Except for Gemma 4 E2B IT, these examples use recorded upstream PyTorch executions on miniature random-weight configurations. Kimi K2 covers its text decoder using Transformers' DeepSeek-V3 implementation. The CLM filter selects the upstream causal language modeling task.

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

## Hugging Face architecture index

[Compare Gemma 4 checkpoints](https://ccs96307.github.io/tensor-atlas/#architecture-overview) to inspect attention types, cross-layer KV sources, PLE inputs, and FFN differences using the public checkpoint configurations.

[Browse the architecture index](https://ccs96307.github.io/tensor-atlas/#architecture-index). The index tracks the 849 `model_type` entries registered by Transformers v5.27.1, including aliases and component configurations, and links to the pinned upstream source. Search by model type, config, class, or task. Entries show whether Tensor Atlas supports a PyTorch trace, a browser demo, or source browsing. The 2017 Transformer baseline is hosted separately in the explorer.

Regenerate the index with `python3 scripts/build_hf_index.py --tag v5.27.1`. The generator reads the upstream AutoConfig and PyTorch model mappings and the release's Git tree. It neither installs the indexed version nor executes model code during indexing.

## GitHub Pages, search, and analytics

The Pages workflow builds a static page for each model with a bundled PyTorch trace. Each page links to the relevant replay in the explorer. The home page links to these model pages and the build includes them in [sitemap.xml](https://ccs96307.github.io/tensor-atlas/sitemap.xml).

The Pages workflow uses the Tensor Atlas GA4 web stream. Set the `GA4_MEASUREMENT_ID` Actions variable to use a different `G-…` ID. Set `GOOGLE_SITE_VERIFICATION` to the `content` value of the Google Search Console HTML verification tag, which goes on the home page. After deployment, verify the URL-prefix property in Search Console and submit `sitemap.xml`. Check the GA4 Realtime report while opening a model page and its replay.

Analytics activates when the measurement ID is present. The explorer sends `model_view`, `trace_open`, `trace_replay_start`, and `trace_replay_complete` events with model IDs and bundled example IDs as applicable. These events omit prompts, tensors, and uploaded trace data. Turn off GA4 enhanced measurement for site search, form interactions, and browser history page changes for this stream.

## Capture an upstream forward pass

Open a bundled PyTorch trace to replay a recorded run. [BERT](https://ccs96307.github.io/tensor-atlas/?model=bert&example=bert-pytorch#explorer) · [T5](https://ccs96307.github.io/tensor-atlas/?model=t5&example=t5-pytorch#explorer) · [Mixtral](https://ccs96307.github.io/tensor-atlas/?model=mixtral&example=mixtral-pytorch#explorer) · [Llama](https://ccs96307.github.io/tensor-atlas/?model=llama&example=llama-pytorch#explorer) · [GPT-2](https://ccs96307.github.io/tensor-atlas/?model=gpt2&example=gpt2-pytorch#explorer) To record your own prompt, create a Python 3.12 environment and install the pinned dependencies. For a Linux CPU environment, use:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r capture/requirements.txt
python capture/llama_trace.py --prompt "Hello, Llama!" --output llama-trace.json
python capture/gpt2_trace.py --prompt "Hello, GPT-2!" --output gpt2-trace.json
python capture/encoder_trace.py bert --prompt "Hello, BERT!" --output bert-trace.json
python capture/encoder_trace.py t5 --prompt "Hello, T5!" --prefix "Hi" --output t5-trace.json
python capture/family_trace.py mixtral --prompt "Hello, Mixtral!" --output mixtral-trace.json
python capture/family_trace.py qwen2 --prompt "Hello, Qwen!" --output qwen2-trace.json
python capture/family_trace.py qwen3 --prompt "Hello, Qwen!" --output qwen3-trace.json
python capture/family_trace.py kimi_k2 --prompt "Hello, Kimi!" --output kimi-k2-trace.json
python capture/family_trace.py glm --prompt "Hello, GLM!" --output glm-trace.json
```

On GitHub Pages, choose **Import trace**, select `llama-trace.json`, and click **Replay PyTorch trace**. The page replays captured values locally. **Return to browser demo** switches to the JavaScript implementation.

The Transformers 4.53.3 capture adapters verify the installed modeling source against v4.53.3 and call the corresponding upstream model once. Hooks observe module outputs. Scoped Python tracing captures Q/K/V around Llama RoPE and after GPT-2’s fused projection. GPT-2 also records the learned position embeddings and their sum with the token embeddings. The JSON preserves the original shapes, dtypes, input IDs, output top-k, and source lines. Tensor previews normally contain the first 12 rows and 16 columns of each display view. Head views display one token per row and concatenate head channels into columns.

BERT captures its encoder output and both directions of attention. T5 accepts independent source text and decoder prefixes, shows the unmasked learned position bias reused within each stack, and preserves the rectangular cross-attention matrix. Mixtral records the selected experts and their normalized coefficients from its router.

The 4-layer Llama and 3-layer GPT-2 configurations use seeded random parameters, CPU eager attention, and UTF-8 byte IDs. No checkpoint download is required. Up to 39 UTF-8 bytes are accepted. For verification and fixture regeneration:

```sh
python -m unittest discover -s capture
python capture/llama_trace.py --output dist/llama-pytorch-example.json
python capture/gpt2_trace.py --output dist/gpt2-pytorch-example.json
node --test
```

### Capture Kimi K2.5 with your own image

Use a separate Python 3.12 environment for Transformers 5.25.1. The exporter checks the pinned Kimi K2.5 and DeepSeek V3 modeling sources.

```sh
python3.12 -m venv .venv-kimi-k25
. .venv-kimi-k25/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r capture/requirements-kimi-k25.txt
python capture/kimi_k25_trace.py --image photo.png --prompt "What is in this image?" --output kimi-k25-trace.json
python -m unittest discover -s capture -p test_kimi_k25_trace.py
```

Open **Import trace**, select the JSON, and use the timeline, arrow buttons, or **Replay PyTorch trace**. The trace includes the resized 16 × 16 RGB image and the tensor samples. Keep that in mind if you share a trace. Use the model map to follow both paths into fusion, and select a heatmap cell to read the captured value. The exporter accepts one image and up to 35 UTF-8 prompt bytes. It uses a reduced configuration with seeded random weights and captures image + text prefill. The rendered top-five tokens demonstrate vocabulary projection. For token-by-token generation, use the cache examples below.

Omit `--image` to use the built-in image. Run `python capture/kimi_k25_trace.py --output dist/kimi_k25-pytorch-example.json` to regenerate the example.

### Capture Kimi K2.5 video + text

Use the same environment. The exporter accepts animated GIF, WebP, or APNG files with at least three frames. It samples the first, middle, and last frames, resizes them to 16 × 8 RGB, and runs one prefill with up to 37 UTF-8 prompt bytes. The replay includes the three frames, both full 24 × 24 vision attention maps per head, the temporal scatter indices and weights, and the two pooled slots that replace the video placeholders.

```sh
python capture/kimi_k25_trace.py --clip animation.gif --prompt "What moves?" --output kimi-video-trace.json
python capture/kimi_k25_trace.py --video --output dist/kimi_k25-video-pytorch-example.json
```

Use **Import trace** to open a capture. The **Image + text** and **Video + text** links switch between the bundled examples.

### Replay Kimi K2.5 KV cache

[Image + text cache replay](https://ccs96307.github.io/tensor-atlas/?model=kimi_k25&example=kimi_k25-cache-pytorch#explorer) · [Video + text cache replay](https://ccs96307.github.io/tensor-atlas/?model=kimi_k25&example=kimi_k25-video-cache-pytorch#explorer)

The generation strip jumps between prefill and individual decode rounds. The timeline can also play all operations in order. In each decoder layer, **Read cached prefix** shows the previous round’s rows, **Write new cache rows** shows the values being appended, and **Reuse cache in MLA** shows both sets of rows as they enter MLA expansion. Select **KV latent** or **Rotary key** to inspect either stored tensor. Cache and position reads have exact source links, and each decode query’s attention view spans all cached positions.

The captures use a miniature random-weight model, batch size 1, CPU eager attention, and Transformers DynamicCache. Each of the one to four fixed decode rounds feeds back the highest-scoring token from the previous round. The cache stores the compressed latent features and the rotary key. MLA expands them for attention after each cache update.

```sh
python capture/kimi_k25_trace.py --image photo.png --prompt "Describe this image." --decode-steps 3 --output image-cache.json
python capture/kimi_k25_trace.py --clip animation.gif --prompt "What moves?" --decode-steps 3 --output video-cache.json
```

To regenerate the bundled cache runs:

```sh
python capture/kimi_k25_trace.py --prompt "Describe this image." --decode-steps 3 --output dist/kimi_k25-cache-pytorch-example.json
python capture/kimi_k25_trace.py --video --decode-steps 3 --output dist/kimi_k25-video-cache-pytorch-example.json
```

### Capture standalone ViT image classification

[Replay the ViT example](https://ccs96307.github.io/tensor-atlas/?model=vit&example=vit-pytorch#explorer). The exporter runs `ViTForImageClassification` once using the same Python 3.12, PyTorch 2.7.1, and Transformers 5.25.1 environment as the Kimi capture. It resizes the input to 16 × 16 RGB, then records 42 operations spanning the strided patch convolution, position embeddings, three encoder blocks, and the [CLS] classifier. The patch channel views rearrange the captured convolution input. Each encoder block includes all four 17 × 17 attention heads, both raw scores and softmax weights.

```sh
python capture/vit_trace.py --image photo.png --output vit-trace.json
python capture/vit_trace.py --output dist/vit-pytorch-example.json
python -m unittest discover -s capture -p test_vit_trace.py
```

Use **Import trace** to load a local JSON. Select a patch row or attention cell to locate it in the input image. The five generic classes demonstrate how the linear head and softmax work on a miniature model with seeded random weights.

### Capture Mistral sliding-window attention

[Replay the Mistral example](https://ccs96307.github.io/tensor-atlas/?model=mistral&example=mistral-pytorch#explorer). Choose a query position in any decoder layer to see which keys are visible, outside the window, or in the future. The mask inspector shows the original additive values and the attention inspector shows the full softmax matrix for each of the four heads. The query selection persists as you step between layers.

The bundled trace uses three layers, a six-token window including the current query, seeded random weights and UTF-8 byte IDs. The pinned `MistralForCausalLM` runs a single CPU eager forward with the KV cache disabled. This example uses the same Python 3.12, PyTorch 2.7.1, and Transformers 5.25.1 environment as the Kimi capture.

```sh
python capture/mistral_trace.py --prompt "Watch the window move." --window 6 --output mistral-trace.json
python capture/mistral_trace.py --output dist/mistral-pytorch-example.json
python -m unittest discover -s capture -p test_mistral_trace.py
```

The exporter accepts up to 39 UTF-8 prompt bytes and windows from 1 to 40. Use **Import trace** to replay the resulting JSON.

### Capture Gemma 2 local and global attention

[Replay Gemma 2 at query 9](https://ccs96307.github.io/tensor-atlas/?model=gemma2&example=gemma2-pytorch&step=d1-mask&query=9#explorer). Each mask or attention step compares the selected query in two adjacent layers. The local layer keeps up to six tokens, including the query, in the bundled trace. The global layer can attend to the full causal prefix. As the query advances, the global layer sees more keys. The local window moves forward and drops older keys.

The exporter runs a miniature `Gemma2ForCausalLM` with seeded random weights, UTF-8 byte IDs, and four layers using the upstream alternating pattern. It captures the actual additive masks, full per-head attention scores after the tanh soft cap, and softmax weights. It uses the same Python 3.12, PyTorch 2.7.1, and Transformers 5.25.1 environment as the Kimi capture.

```sh
python capture/gemma2_trace.py --prompt "Compare local and global." --window 6 --output gemma2-trace.json
python capture/gemma2_trace.py --output dist/gemma2-pytorch-example.json
python -m unittest discover -s capture -p test_gemma2_trace.py
```

Import the resulting JSON in the explorer to replay your own prompt. The exporter accepts up to 39 UTF-8 prompt bytes and local windows from 1 to 40.

### Capture Gemma 3 image and text

[Replay Gemma 3](https://ccs96307.github.io/tensor-atlas/?model=gemma3&example=gemma3-pytorch#explorer). This miniature upstream `Gemma3ForConditionalGeneration` runs a single CPU eager prefill. SigLIP encodes sixteen patches, then the projector averages 2 × 2 neighborhoods, normalizes them and maps the four resulting vectors into text space. The decoder inserts them into four image slots.

[Compare the local and global masks](https://ccs96307.github.io/tensor-atlas/?model=gemma3&example=gemma3-pytorch&step=d5-mask&query=10#explorer). The six-layer example uses five local layers and one global layer. The global mask makes the entire earlier prefix visible. The local mask drops older keys outside its window. Within one image block, later image keys can remain visible to earlier image queries. The replay shows the actual additive masks and their per-head probabilities.

Use the same Python environment as the Kimi capture. The exporter checks both upstream source files. The run uses seeded random weights, including a randomly initialized multimodal projection matrix. The exporter resizes one image to 16 × 16 and accepts a prompt of up to 35 UTF-8 bytes.

```sh
python capture/gemma3_trace.py --image photo.png --prompt "What is in the image?" --window 6 --output gemma3-trace.json
python capture/gemma3_trace.py --output dist/gemma3-pytorch-example.json
python -m unittest discover -s capture -p test_gemma3_trace.py
```

Use **Import trace** to load the generated JSON in the explorer.

### Capture Qwen3-VL image and text

[Replay the Qwen3-VL example](https://ccs96307.github.io/tensor-atlas/?model=qwen3_vl&example=qwen3_vl-pytorch#explorer). The replay follows sixteen packed patches through three vision blocks, merges the final features into four image placeholders, and shows the time, height, and width coordinates used by M-RoPE. The model map links each vision block to its DeepStack addition after the matching decoder block. Inspect the **Before addition**, **Visual addend**, and **After addition** tensors.

Use the same Python environment as the Kimi capture. This runs one upstream `Qwen3VLForConditionalGeneration` CPU eager prefill with seeded random weights, one 16 × 16 image, and up to 35 UTF-8 prompt bytes. The miniature vision tower taps layers 1–3 and the miniature decoder has four layers.

```sh
python capture/qwen3_vl_trace.py --image photo.png --prompt "Describe the image." --output qwen3-vl-trace.json
python capture/qwen3_vl_trace.py --output dist/qwen3_vl-pytorch-example.json
python -m unittest discover -s capture -p test_qwen3_vl_trace.py
```

Load the result with **Import trace**.

### Capture Qwen3-VL video and text

[Replay the Qwen3-VL clip](https://ccs96307.github.io/tensor-atlas/?model=qwen3_vl&example=qwen3_vl-video-pytorch#explorer). The exporter samples four frames from an animated GIF, WebP, or APNG, resizes them to 16 × 8, and packs two frames per temporal group. The two groups have their own vision attention matrices and each supplies two video slots to the language model.

The prompt includes a text label for the midpoint timestamp of each group. The timeline inspector shows those seconds and the separate integer Time coordinate actually passed to M-RoPE. The DeepStack panels link values before and after each injection to the addend captured in the vision tower.

```sh
python capture/qwen3_vl_trace.py --clip animation.gif --prompt "What moves?" --output qwen3-vl-video.json
python capture/qwen3_vl_trace.py --video --output dist/qwen3_vl-video-pytorch-example.json
```

The same miniature architecture runs one CPU eager prefill with seeded random weights. The available prompt space depends on the timestamp labels and is bounded by a 64-token byte-encoded input. Select **Import trace** to replay the JSON.

## Add an architecture

- Register the model, family, and reference in `dist/models.mjs`. Assign each trace step a stable operation ID and a visible group.
- Reuse the numerical operations in `dist/transformer.mjs` where they match the architecture. The Llama demo retains its original runner in `dist/llama.mjs`.
- The runner returns token IDs and a trace keyed by operation ID. Entries carry rows and tensor shapes, with optional attention heads, variants, or expert selections.
- Run `node --test` to check model coverage, causal and bidirectional attention, cross-attention, and expert routing.

## License

Apache License 2.0. See [LICENSE](LICENSE).


## Gemma 4 E2B IT · pretrained text replay

[Token embedding](https://ccs96307.github.io/tensor-atlas/?model=gemma4&example=gemma4-pytorch&step=embed#explorer) · [Layer 16 PLE](https://ccs96307.github.io/tensor-atlas/?model=gemma4&example=gemma4-pytorch&step=d16-ple#explorer) · [Residual merge](https://ccs96307.github.io/tensor-atlas/?model=gemma4&example=gemma4-pytorch&step=d16-sum#explorer) · [Local KV](https://ccs96307.github.io/tensor-atlas/?model=gemma4&example=gemma4-pytorch&step=d16-k#explorer) · [Global KV](https://ccs96307.github.io/tensor-atlas/?model=gemma4&example=gemma4-pytorch&step=d20-v#explorer)

This example uses the published [Google checkpoint](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) and its tokenizer, not a miniature model. It runs a single text prompt (BOS, no chat template) through Hugging Face Gemma4ForConditionalGeneration on CPU, FP32 eager attention. No image/audio towers are executed. The browser replays previews, not the weights. Layers use one-based numbers; source slices use zero-based indices.

The trace groups the once-prepared embedding slices by destination layer for teaching, not wall-clock timing. Each slice is observed again at the decoder. Per step, JSON contains original dimensions and at most 12 token rows × 16 columns (head dimensions flattened for Q/K/V). All eight attention matrices are retained. The output ranking uses the full last-token vocabulary. The exporter checks shared Python object identity for K **and** V and compares the instrumented logits bit-for-bit with a separate uninstrumented forward. It records the residual before in-place scaling. This is cross-layer reuse with use_cache=False, not autoregressive cache replay.

Reproduce from the repository root with Python 3.12, enough RAM for FP32 weights and ~10 GB of local checkpoint storage. Accept the upstream license and authenticate with Hugging Face if required. The script verifies the exact model source, config, tokenizer and weight digests. The JSON includes your prompt and token labels.

```sh
python3.12 -m venv .venv-e2b
. .venv-e2b/bin/activate
python -m pip install -r capture/requirements-gemma4.txt
hf download google/gemma-4-E2B-it --revision 4adf15748de9e1a0097b6274cee9c15836c41c37 --include config.json tokenizer.json tokenizer_config.json model.safetensors --local-dir ../e2b-checkpoint
python capture/gemma4_e2b_trace.py --checkpoint ../e2b-checkpoint --prompt "Edge AI" --output /tmp/e2b.json
node --test test/gemma4.test.mjs
```

Use **Import trace** for the new file. The test above validates the bundled fixture. To regenerate it, omit the output argument. The exporter rejects prompts over 12 tokens including BOS or 255 bytes. Matching metadata and sampled arithmetic are integrity checks, not cryptographic proof of an imported file’s origin.
