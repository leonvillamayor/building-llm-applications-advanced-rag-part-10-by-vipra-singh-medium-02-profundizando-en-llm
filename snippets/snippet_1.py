# Ensamblado típico del prompt (pseudocódigo)
prompt = [
    {"role": "system", "content": SYSTEM_INSTRUCTIONS},
    {"role": "system", "content": f"Contexto:\n{join_chunks(top_k_chunks)}"},
    {"role": "user", "content": user_query},
]
response = llm.chat(prompt, tools=available_tools)