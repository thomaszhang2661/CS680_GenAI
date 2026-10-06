# CS680 GenAI

Coursework for CS680 (Foundations of Generative AI).

## Structure

- `hw1/` — Homework 1: architecture ablations on [nanoGPT](https://github.com/karpathy/nanoGPT) (Shakespeare-char)
  - `nanoGPT/` — modified nanoGPT (`model.py`, `bench.py`); RMSNorm, SwiGLU, GQA, RoPE / no positional encoding variants
  - `nanoGPT/logs/` — training logs for each run
  - `*.png` — loss / validation curves
  - `homework1 (1).pdf` — assignment; `6180 foundation of gen AI.{docx,pdf}` — report

Model checkpoints (`*.pt`) are not tracked.
