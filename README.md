# Transformer Architecture Dimension Cheat Sheet

**[View Live Web Version](https://jeff-mason.github.io/transformer-dimension-cheatsheet/)**

A concise, single-page reference tracking every tensor shape through a causal Transformer—from token embedding and KV caching through feed-forward layers and vocabulary logits.

## What Makes This Sheet Different

Most Transformer diagrams show only training or prompt-processing shapes (`N × d_model`). During actual inference, a causal LLM runs in two distinct phases with completely different matrix dimensions and hardware bottlenecks:

1. **Prefill Phase (Matrix Mode — `N × d_model`):** All `N` prompt tokens move through the network simultaneously using matrix-matrix multiplications (**GEMM**), making prefill **compute-bound (FLOPS)**.
2. **Autoregressive (AR) Decode Phase (Vector Mode — `1 × d_model`):** Prior tokens remain frozen in the **KV Cache** (`(N+1) × d_k`). Only the single newest token (x<sub>N+1</sub>) travels through the layers as a `1 × d_model` vector using vector-matrix multiplications (**GEMV**), making token generation **memory-bandwidth-bound (GB/s)**.

## Files Included

* **`transformer_dimension_cheat_sheet.pdf`** — Ready-to-print single-page US Letter PDF.
* **`transformer_dimension_cheat_sheet.html`** — Clean, dependency-free HTML/CSS source formatted with `@page` print rules so you can customize, extend, or print directly from your browser.

## License

This work is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org) by Jeff Mason. Feel free to print, share in study groups, or adapt with attribution.
