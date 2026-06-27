gen_cfg = GenerationConfig(
    max_new_tokens=512,
    stop_strings=["</answer>", "\n\nPregunta:"],
)