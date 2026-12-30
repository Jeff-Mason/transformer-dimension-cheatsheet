# Transformer Tensor Dimensions & LLM Execution Steps single page summaries

Two complementary, single-page visual references explaining how causal Large Language Models work—combining a **tabular tensor-dimensions** with a **high-level execution steps** across Prefill and Autoregressive Decode.

### Live Web Versions (Print-Ready HTML)
* **[Transformer Architecture Dimension Cheat Sheet](https://jeff-mason.github.io/transformer-llm-cheatsheets/transformer_dimension_cheat_sheet.html)** — Table of matrix & vector shapes.
* **[High-Level Execution Sequence of an Autoregressive LLM](https://jeff-mason.github.io/transformer-llm-cheatsheets/LLM_Execution_Sequence.html)** — High level steps from tokenization to `[EOS]`.

---

## Why Two Phases? (Prefill vs. Autoregressive Decode)

Many Transformer diagrams show only training or prompt-processing shapes (`N × d_model`). During actual inference, a causal LLM runs in two distinct phases with completely different matrix dimensions and hardware bottlenecks:

1. **Prefill Phase (Matrix Mode — `N × d_model`):** All `N` prompt tokens move through the network simultaneously using General Matrix-Matrix Multiplications (**GEMM**), making prefill **compute-bound (FLOPS)**.
2. **Autoregressive (AR) Decode Phase (Vector Mode — `1 × d_model`):** Prior tokens remain frozen in the **KV Cache** (`(N+1) × d_k`). Only the single newest token (x<sub>N+1</sub>) travels through the layers as a `1 × d_model` vector using General Matrix-Vector Multiplications (**GEMV**), making token generation **memory-bandwidth-bound (GB/s)**.

---

## Files Included

### 1. Transformer Architecture Dimension Cheat Sheet
* **`transformer_dimension_cheat_sheet.pdf`** — Ready-to-print single-page US Letter PDF.
* **`transformer_dimension_cheat_sheet.html`** (`index.html`) — Self-contained HTML/CSS source with `@page` print rules.

### 2. High-Level Execution Sequence of an Autoregressive LLM
* **`LLM_Execution_Sequence.pdf`** — Ready-to-print single-page US Letter PDF walking through Prefill (Steps 1–3) and the AR Decode Loop (Steps 4–9).
* **`LLM_Execution_Sequence.html`** — Self-contained HTML/CSS source covering model-specific tokenization, RoPE vs. additive positional encoding, residual paths, KV caching, weight tying vs. untied `lm_head`, Softmax, and Top-K / Top-P sampling.

---

## License

This work is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org) by Jeff Mason. Feel free to print or adapt with attribution.
