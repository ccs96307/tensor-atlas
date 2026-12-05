# Tensor Atlas roadmap

Start with a Transformer implementation, turn its modules into an interactive architecture, and replay a run so a reader can follow the data from input to output. Llama was the first model. The original 2017 Transformer is the comparison baseline as the catalog grows.

The browser demos compute their tensors with miniature, deterministic random-weight models. Source references point to upstream implementations. A trace captured by executing upstream PyTorch with a specific checkpoint is a separate milestone.

## Delivered foundation

- [x] Publish a public, responsive explorer and Apache-2.0 source on GitHub.
- [x] Run and replay a deterministic Llama forward pass with module and operation views.
- [x] Inspect attention heads, Q/K/V tensors, tensor shapes, value slices, token IDs, and the output distribution.
- [x] Link operations to the corresponding Hugging Face source or the original Transformer paper.
- [x] Use the original Transformer as the baseline and cover encoder-only, encoder–decoder, dense decoder, and sparse MoE families.
- [x] Add Llama, GPT-2, BERT, T5, and Mixtral, including encoder memory, bidirectional attention, and expert routing.
- [x] Deploy automatically on pushes to main with revisioned assets.

## Phase 1 · Follow and explain an execution

Exit criterion. A reader can follow each demo from input to output, open a specific operation, and explain where its values came from.

- [x] Show a whole-model data-flow map. For encoder–decoder models, distinguish the source path, decoder-prefix path, and encoder memory supplying cross-attention.
- [x] Keep the selected module synchronized with playback and connect overview nodes to operation details.
- [x] Label the runtime that produced each tensor and provide separate links to the executing browser code and the upstream architecture reference.
- [x] Share model, operation, and tensor-variant links without including user input.
- [x] Run topology and trace-contract checks before Pages deploys changes.

## Phase 2 · Record and replay upstream model execution

Exit criterion. A trace captured from a pinned Hugging Face Llama implementation opens in the same explorer with verified tensors and provenance. The initial adapter uses seeded random weights.

- [x] Define a versioned run format with model ID, execution metadata, step order, tensor shapes, sampled values, and optional variants. Export a bounded snapshot from a browser run.
- [x] Import and validate browser trace files and captures from the pinned PyTorch Llama adapter. Show unsupported versions, missing operations, truncated samples, and unreadable files.
- [x] Add a local PyTorch adapter for a pinned Hugging Face Llama release. Capture input IDs, embedding, RMSNorm, Q/K/V, RoPE, attention, residuals, MLP, and logits from a forward pass.
- [x] Test captured values and logits against an uninstrumented upstream forward pass. Include a small, reproducible capture fixture.
- [x] Add exact executing Python file and line provenance to the captured Llama operations. Label supplied input IDs separately.
- [ ] Extend exact source provenance to other adapters and execution backends. Distinguish measured data, derived values, and unsupported details.
- [ ] Add a small pretrained checkpoint and real model tokenizer. Record versions, checkpoint revision, dtype, device, inputs, and attention backend.
- [ ] Document capture fidelity for eager, fused, and compiled execution. Expose backend-specific operation boundaries and fallback behavior.
- [ ] Add local live capture with cancellation and progress. Keep GitHub Pages usable with local execution and imported traces.

## Phase 3 · Make the trace easier to read and compare

Exit criterion. A reader can compare two architectures or inputs and explain a concrete change in shape, attention, or output.

- [ ] Add side-by-side model comparison against the original Transformer with aligned stages, independent playback, and architecture differences.
- [ ] Track tensor dependencies at operation level. Show residuals, cross-attention fan-out, expert branches, shared weights, and fused operations.
- [ ] Add tensor axis labels, token labels, row/column slicing, numerical tables, scale controls, and CSV export.
- [ ] Show attention logits, masking, softmax, and value mixing as separate inspectable operations.
- [ ] Add dimensional and numerical traces for normalization, position encodings, MLP gates, and router scoring.
- [ ] Inspect prefill and token-by-token decoding with KV-cache reads, writes, reuse, and sequence growth.
- [ ] Compare runs with different prompts, token positions, model variants, and decoding settings. Keep probability and activation comparisons aligned to their axes.
- [ ] Add explainers, examples, reversible playback controls, keyboard shortcuts, Traditional Chinese localization, and an accessibility audit.
- [ ] Add graph zoom, search, breadcrumbs, and navigation for deep stacks without losing position.

## Phase 4 · Expand and maintain architecture coverage

Exit criterion. Contributors can add a verified model without editing the explorer shell, and readers can see the coverage of each entry.

- [ ] Separate reusable operations, model adapters, topology, and presentation metadata. Document a small adapter interface and provide a contributor example.
- [x] Index the registered model types in a pinned Hugging Face release with source links and Tensor Atlas support labels.
- [x] Add a second pinned PyTorch capture adapter for GPT-2 and verify it against the uninstrumented upstream model.
- [ ] Extend the release index into a compatibility matrix for individual operations, configurations, runtimes, and trace fidelity.
- [x] Add Qwen2 / 2.5 text, Qwen3, Kimi K2 text, and GLM-4 upstream forward replays.
- [x] Add BERT, T5, and Mixtral upstream replays covering bidirectional attention, encoder–decoder cross-attention, and sparse routing.
- [x] Add Mistral replay with captured sliding-window masks and all attention heads per layer.
- [x] Add Gemma 2 replay with paired local and global causal layers and captured soft caps.
- [x] Add Gemma 3 image and text replay with SigLIP, projection, fusion, and local/global multimodal attention.
- [x] Add Qwen3-VL image and text replay with M-RoPE and DeepStack additions.
- [x] Add Qwen3-VL video and text replay with temporal patch groups, timestamp text, and M-RoPE coordinates.
- [ ] Add more dense decoder variants and other Qwen releases. Prioritize architectural features distinct from the existing examples.
- [ ] Add an additional sparse architecture with distinct routing, plus a long-context variant with sliding-window or sparse attention.
- [ ] Add encoder-only task heads and encoder–decoder variants such as BART.
- [x] Add Kimi K2.5 image + text replay with separate input paths, vision attention, multimodal projection and fusion, MLA, and MoE.
- [x] Add Kimi K2.5 video replay with cross-frame attention, temporal merge, and video–text fusion.
- [x] Add Kimi K2.5 image and video KV-cache replay across prefill and greedy decode steps.
- [x] Add a standalone ViT classification replay with patch projection, per-layer attention, and CLS readout.
- [ ] Support architecture discovery from installed Hugging Face configs or exported model graphs. Keep manual overrides for semantic grouping and source provenance.
- [ ] Add a release and compatibility process for incoming model families, upstream changes, fixtures, and community contributions.

## Phase 5 · Improve scale and reliability

- [ ] Move large browser computations to workers, add cancellation, and keep UI responsive while retaining deterministic results.
- [ ] Add capture size budgets, tensor sampling controls, sparse/lazy storage, and virtualized large graphs.
- [ ] Benchmark startup, rendering, trace import, and browser memory. Report computation timings with the execution context and measurement limits.
- [ ] Expand automated validation to upstream parity, source-link drift, browser smoke tests, mobile layout, and accessibility.
- [ ] Harden trace import and local capture boundaries. Treat imported data as data, validate dimensions and sizes, and keep prompts local by default.
- [ ] Publish reproducible release notes, model contribution templates, and deployment and troubleshooting guides.
