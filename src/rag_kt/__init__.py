"""RAG-KT: Retrieval-Augmented Knowledge Tracing."""

import os

# Configure Hugging Face before any heavy library import so users can override
# both variables in their shell if needed.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

__version__ = "0.1.0"
