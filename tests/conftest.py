"""
Pytest configuration: fix seeds for reproducible tests.
"""
import random

import numpy as np
import pytest


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "browser: mark test as browser integration (requires Playwright + playwright install)",
    )


@pytest.fixture(autouse=True)
def fix_seeds():
    """Fix random seeds for reproducibility in tests."""
    random.seed(42)
    np.random.seed(42)
    try:
        import torch
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass
