"""Parallel Geometry and Cost Engine — public API surface."""

from engine.api import (
    EstimateRequest,
    EstimateResult,
    estimate_flooring,
    estimate_project,
)
from engine.catalog import MaterialCatalog
from engine.geometry import has_cpp_kernels
from engine.models import (
    Assembly,
    AssemblyBreakdown,
    CostLineItem,
    EstimateFailure,
    MaterialRule,
    ProjectEstimateRequest,
    ProjectEstimateResult,
    Space,
    ValidationIssue,
)

__all__ = [
    "Assembly",
    "AssemblyBreakdown",
    "CostLineItem",
    "EstimateFailure",
    "EstimateRequest",
    "EstimateResult",
    "MaterialCatalog",
    "MaterialRule",
    "ProjectEstimateRequest",
    "ProjectEstimateResult",
    "Space",
    "ValidationIssue",
    "estimate_flooring",
    "estimate_project",
    "has_cpp_kernels",
]
