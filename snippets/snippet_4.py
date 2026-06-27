from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

gen_cfg = GenerationConfig(
    temperature=0.0,   # greedy, máxima fidelidad al contexto
    do_sample=False,
    max_new_tokens=512,
)