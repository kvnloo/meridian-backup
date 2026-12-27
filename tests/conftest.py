"""Shared test fixtures for device resource limits."""

import pytest


@pytest.fixture
def cuda_budget(monkeypatch):
    """Expose one simulated card to the native CUDA allocator (and torch.cuda if installed)."""
    from meridian._native.api import cuda
    try:
        import torch
    except ImportError:
        torch = None

    def report(name, replacement):
        if torch is not None:
            monkeypatch.setattr(torch.cuda, name, replacement)
        monkeypatch.setattr(cuda, name, staticmethod(replacement))

    return report
