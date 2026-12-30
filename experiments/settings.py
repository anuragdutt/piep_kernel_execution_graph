"""Values agreed with the first author on 25 and 26 December 2026. A program may use these as defaults; it must ask for
every other value as a required argument, never choose one itself."""

GPUS = [2, 4]
MODES = ["tp", "pp", "dp"]
BATCHES = [8, 16, 32, 64]                      # total over all GPUs; in DP each GPU gets its share
MODULE_PREFILL_LENGTHS = [128, 256, 512, 1024]  # prompt tokens when a module is measured on its own
PROMPTS = [512, 1024]                          # whole-model runs
NEW_TOKENS = [512, 1024]                       # whole-model runs
SAMPLE_SECONDS = (5, 6)                        # length of one energy sample
RUN_CACHES = [1024, 2048]                       # tokens the KV cache is allocated for in whole runs
FAMILIES = {"vicuna": ["vicuna-7b", "vicuna-13b", "vicuna-33b"], "llama": ["llama-7b", "llama-13b", "llama-70b"],
            "mistral": ["mistral-8b", "mistral-24b", "mixtral-8x7b"], "qwen": ["qwen-8b", "qwen-14b", "qwen-32b"]}
FAMILY = {model: family for family, models in FAMILIES.items() for model in models}


def run_cache(tokens):
    """KV cache length for a whole run of `tokens` (prompt and new ones): the shortest agreed length that holds it. Decode
    attention is about 11 % slower with a cache for 1,536 tokens than with 1,024 or 2,048, so runs of 512 + 1,024 and
    1,024 + 512 tokens use 2,048, as the modules do (agreed on 29 December 2026)."""
    for length in RUN_CACHES:
        if tokens <= length:
            return length
    raise ValueError(f"no KV cache length is agreed for {tokens} tokens, only {RUN_CACHES}")
