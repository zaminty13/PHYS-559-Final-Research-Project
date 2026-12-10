"""Paper-based broadband filters, kept separate from the simple LC baseline."""

from .coupled_mode import (
    FilterDesign, TABLE_I_PRODUCTS, adapted_design, paper_fourth_order,
    paper_sixth_order,
)

__all__ = [
    "FilterDesign", "TABLE_I_PRODUCTS", "adapted_design", "paper_fourth_order",
    "paper_sixth_order",
]
