"""Dual-backend pixel-level stamp rendering (C++ GalSim default, JAX-GalSim optional)."""

from .render import (
    JAX_SUPPORTED_PROFILES,
    JAX_SUPPORTED_PSFS,
    GalaxyParams,
    PsfSpec,
    get_backend_module,
    render_batch,
    render_stamp,
)

__all__ = [
    "JAX_SUPPORTED_PROFILES",
    "JAX_SUPPORTED_PSFS",
    "GalaxyParams",
    "PsfSpec",
    "get_backend_module",
    "render_batch",
    "render_stamp",
]
