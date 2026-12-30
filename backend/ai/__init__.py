"""
AI Provider Architecture for AI Fashion Stylist.

Primary: Google Gemini (`google-genai` SDK)
Backup:  Local Ollama (`qwen3.5:4b`)
Central: AIModelManager with configurable failover and usage tracking.
"""

from .base import (
    AIErrorCategory,
    AIProvider,
    AIProviderError,
    AIRequest,
    AIResponse,
    AIUsageTracker,
)
from .features import (
    run_garment_analysis,
    run_outfit_recommendations,
    run_product_comparison,
    run_shopping_query_interpretation,
    run_stylist_chat,
)
from .gemini_provider import GeminiProvider
from .model_manager import AIModelManager, get_ai_manager, reset_ai_manager
from .ollama_provider import OllamaProvider

__all__ = [
    "AIErrorCategory",
    "AIModelManager",
    "AIProvider",
    "AIProviderError",
    "AIRequest",
    "AIResponse",
    "AIUsageTracker",
    "GeminiProvider",
    "OllamaProvider",
    "get_ai_manager",
    "reset_ai_manager",
    "run_garment_analysis",
    "run_outfit_recommendations",
    "run_product_comparison",
    "run_shopping_query_interpretation",
    "run_stylist_chat",
]
