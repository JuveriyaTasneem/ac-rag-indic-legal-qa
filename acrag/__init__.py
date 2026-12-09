"""AC-RAG: Adaptive Confidence-Aware Retrieval-Augmented Generation.

Training-free entropy routing over hybrid BGE-M3 retrieval tiers (k = 0, 3, 8)
for low-resource Indic legal question answering.
"""

from .config import ACRAGConfig
from .entropy import length_normalized_entropy
from .retriever import HybridRetriever
from .pipeline import ACRAG
from .metrics import token_f1, rouge_l, citation_faithfulness

__all__ = [
    "ACRAGConfig",
    "length_normalized_entropy",
    "HybridRetriever",
    "ACRAG",
    "token_f1",
    "rouge_l",
    "citation_faithfulness",
]

__version__ = "1.0.0"
