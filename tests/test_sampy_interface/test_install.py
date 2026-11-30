"""Tests for the SAMpy installation hint."""

import tomllib
from pathlib import Path

from ales_nrm.sampy_interface._install import (
    SAMPY_REQUIREMENT,
    sampy_import_error,
)

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_requirement_matches_dependency_group() -> None:
    """The install hint matches the ``sampy`` dependency group."""
    with _PYPROJECT.open("rb") as f:
        groups = tomllib.load(f)["dependency-groups"]
    assert groups["sampy"] == [SAMPY_REQUIREMENT]


def test_import_error_message() -> None:
    """The error names the feature and the install command."""
    err = sampy_import_error("my_feature")
    assert isinstance(err, ImportError)
    assert "SAMpy is required for my_feature" in str(err)
    assert f'pip install "{SAMPY_REQUIREMENT}"' in str(err)
