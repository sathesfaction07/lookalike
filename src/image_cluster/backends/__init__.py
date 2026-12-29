from importlib import import_module

from .base import EmbeddingBackend, ModelError, PictureError

# Loaded only when asked for: torch is large, and boto3 is only needed for Titan.
BACKENDS = {
    "resnet50": ("local", "LocalBackend"),
    "efficientnet_b0": ("local", "LocalBackend"),
    "gemini": ("gemini", "GeminiBackend"),
    "titan": ("titan", "TitanBackend"),
}
INSTALL = {"boto3": 'pip install -e ".[titan]"'}


def get_embedding_backend(name: str, **options) -> EmbeddingBackend:
    if name not in BACKENDS:
        raise ModelError(f"There is no model {name!r}. There are: {', '.join(BACKENDS)}")
    module, kind = BACKENDS[name]
    try:
        found = import_module(f"{__name__}.{module}")
    except ImportError as e:
        hint = INSTALL.get(e.name or "", "pip install -e .")
        raise ModelError(f"{name} needs {e.name}. Install it with: {hint}") from e
    return getattr(found, kind)(name=name, **options)


__all__ = ["BACKENDS", "EmbeddingBackend", "ModelError", "PictureError", "get_embedding_backend"]
