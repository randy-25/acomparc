# Optional FP32 generation and KV-cache check

The [generation notebook](01_generate.ipynb) loads the full FP32 model on the host, processes a 32-token prompt and generates 20 tokens. It checks the input lengths during prefill and decoding and writes `experiments/generation_kv_cache/build/generation.json`. For the current host workflow, see [host text generation](../../tests/sw/full/README.md#host-text-generation).
