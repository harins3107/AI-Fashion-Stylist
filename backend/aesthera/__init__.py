"""
AESTHÉRA — Visual Fashion Intelligence Module for AI Fashion Stylist.

Combines:
1. Hugging Face SegFormer-B2 (`mattmdjaga/segformer_b2_clothes`) multi-garment segmentation
2. Hugging Face Marqo-FashionSigLIP (`Marqo/marqo-fashionSigLIP`, INT8 ONNX CPU) vision-language embeddings
3. Custom Kaggle-trained Multi-Task Fashion Adapter (`AESTHERAFashionAdapter`) for Indian + Western wear
4. CIELAB colour clustering + budget-aware 3-route outfit building (`closest`, `smart_budget`, `your_version`)
5. Central AIModelManager (Gemini -> Ollama) natural-language styling explanations
"""

from .model import (
    AESTHERA_CATEGORIES,
    AESTHERA_GENDERS,
    AESTHERA_USAGES,
    AESTHERAFashionAdapter,
    INDIAN_ETHNIC_CATEGORIES,
)

__all__ = [
    "AESTHERA_CATEGORIES",
    "AESTHERA_GENDERS",
    "AESTHERA_USAGES",
    "AESTHERAFashionAdapter",
    "INDIAN_ETHNIC_CATEGORIES",
]
