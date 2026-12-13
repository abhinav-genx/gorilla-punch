# llama.cpp GGUF converter (vendored)

`conversion/` and `gguf-py/` come from [llama.cpp](https://github.com/ggml-org/llama.cpp)
(MIT licence, see `LICENSE-llama.cpp`), at the commit in `COMMIT`. Gorilla Punch uses them
to write exported models as GGUF files for llama.cpp, Ollama and LM Studio.

Two small changes, both marked `Gorilla Punch` in `conversion/base.py`:

- 4-bit export: the file type `MOSTLY_Q4_0` writes Q4_0 weights.
- The sentencepiece check runs before importing sentencepiece, so models with a BPE
  tokenizer (Qwen, SmolLM, Llama 3) convert without it installed.
