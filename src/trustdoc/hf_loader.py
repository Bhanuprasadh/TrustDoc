from typing import Any


def load_hf_pretrained(loader: Any, model_name: str, **kwargs: Any) -> Any:
    """Load a cached Hugging Face model/tokenizer offline first to avoid network stalls."""
    try:
        return loader.from_pretrained(model_name, local_files_only=True, **kwargs)
    except OSError:
        return loader.from_pretrained(model_name, **kwargs)
