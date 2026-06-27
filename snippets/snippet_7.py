# Ejemplo conceptual con outlines JSON
from outlines import generate, models
from pydantic import BaseModel

class Citation(BaseModel):
    chunk_id: int
    quote: str

generator = generate.json(models("openai/gpt-4o-mini"), Citation)