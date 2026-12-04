"""Names and evaluation metrics shared by the runner and report."""

PROTOCOL_VERSION = 2

HUB_GROUP_SIZES = (4, 8, 16, 32)
HUB_SWEEP_METHODS = {k: f"hub-only-k{k}" for k in HUB_GROUP_SIZES}
HUB_METHOD_GROUP_SIZES = {method: k for k, method in HUB_SWEEP_METHODS.items()}

MODELS = {
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B", "main"),
    "mistral-7b-v0.3": ("mistralai/Mistral-7B-v0.3", "main"),
    "gpt-j-6b": ("EleutherAI/gpt-j-6B", "float16"),
}
METHODS = {
    "fp16": "FP16 weights",
    "mxfp4": "MXFP4",
    "nvfp4": "NVFP4 (1D)",
    "m2xfp": "M²XFP (Sg-EM)",
    "signhub": "SignHUB-MX Weight (HUB + scale)",
    "signhub-hub-only": "SignHUB-MX Weight (HUB only)",
    "signhub-scale-only": "SignHUB-MX Weight (scale only)",
    **{method: f"Dynamic HUB only (K={k})" for k, method in HUB_SWEEP_METHODS.items()},
}


def hub_configuration(method: str) -> dict[str, int | float | str]:
    """Describe the fixed-scale adaptive HUB-only ablation."""
    k = HUB_METHOD_GROUP_SIZES.get(method)
    if k is None:
        return {}
    return {
        "hub_group_size": k,
        "scale_block_size": 32,
        "scale_multiplier": 1.0,
        "weight_grid_selection": "per_group_mse_standard_or_hub",
        "tie_breaking": "standard_on_equal_mse",
        "metadata_bits_per_group": 1,
        "equivalent_weight_bits": 4 + 8 / 32 + 1 / k,
    }
TRACKS = {
    "weight-only": "FP16",
    "w4a4": "MXFP4",
}
PPL_TASKS = {
    "wikitext2": ("Salesforce/wikitext", "wikitext-2-raw-v1", "test"),
    "c4": ("allenai/c4", "en", "validation"),
}
PRIMARY_METRICS = {
    "wikitext2": "ppl",
    "c4": "ppl",
    "hellaswag": "acc_norm,none",
    "arc_challenge": "acc_norm,none",
    "arc_easy": "acc_norm,none",
    "gsm8k": "exact_match,flexible-extract",
}
TASK_LABELS = {
    "wikitext2": "WikiText-2 PPL ↓",
    "c4": "C4 PPL ↓",
    "hellaswag": "HellaSwag Acc_norm ↑",
    "arc_challenge": "ARC-C Acc_norm ↑",
    "arc_easy": "ARC-E Acc_norm ↑",
    "gsm8k": "GSM8K EM ↑",
}
