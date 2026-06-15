# file: geometry/__init__.py
"""Stiefel-manifold primitives for Riemannian aggregation."""
from geometry.stiefel import (
    polar_projection, tangent_projection, lifting, retraction,
)

__all__ = ["polar_projection", "tangent_projection", "lifting", "retraction"]
