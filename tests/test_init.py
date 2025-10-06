"""Tests for the package initialization."""

import prc_data_challenge


def test_version() -> None:
    """Test that version is defined."""
    assert hasattr(prc_data_challenge, "__version__")
    assert isinstance(prc_data_challenge.__version__, str)
    assert prc_data_challenge.__version__ == "0.1.0"
