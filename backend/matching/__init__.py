"""
Match My Outfit — Personalised Garment Matching & Recommendation Engine.

Reuses the existing FastAPI backend, central AIModelManager (Gemini primary ->
Ollama backup), CV garment preprocessor, CIELAB/CIEDE2000 color science,
user style profile context, and multi-provider Shopping Studio router.
"""

from .models import (
    CompatibilityBreakdown,
    GarmentAnalysisResult,
    MatchFeedbackRecord,
    MatchRecommendationResponse,
    MatchedProductItem,
    StylingSpecification,
)

__all__ = [
    "CompatibilityBreakdown",
    "GarmentAnalysisResult",
    "MatchFeedbackRecord",
    "MatchRecommendationResponse",
    "MatchedProductItem",
    "StylingSpecification",
]
