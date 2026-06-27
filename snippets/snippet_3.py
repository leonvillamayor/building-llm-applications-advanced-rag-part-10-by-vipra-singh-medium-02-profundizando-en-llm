def budget_check(system_tokens: int, query_tokens: int,
                 model_max: int, retrieval_max_ratio: float = 0.5) -> int:
    fixed = system_tokens + query_tokens + 200  # margen de seguridad
    retrieval_budget = int((model_max - fixed) * retrieval_max_ratio)
    return max(0, retrieval_budget)

# Ejemplo: Llama-3 8B Instruct (8K nativos, ~6K efectivos)
budget = budget_check(system_tokens=400, query_tokens=80, model_max=6000)
# -> ~2660 tokens para chunks => ~5 chunks de 500 tokens