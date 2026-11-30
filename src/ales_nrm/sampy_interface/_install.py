"""Installation hint for the optional SAMpy dependency.

SAMpy is not available on PyPI. This module holds the pinned requirement
and builds the error raised when SAMpy cannot be imported.
"""

SAMPY_REQUIREMENT = (
    "sampy-ami @ git+https://github.com/jordan-stone/SAMpy.git"
    "@d3dfa08b4d4c113a857298b1d8510f472c169f5d"
)


def sampy_import_error(feature: str) -> ImportError:
    """Build the error raised when SAMpy cannot be imported.

    Args:
        feature: Name of the function or feature that needs SAMpy,
            used in the message.

    Returns:
        ImportError with installation instructions.
    """
    return ImportError(
        f"SAMpy is required for {feature} but could not be "
        "imported. Install it with:\n"
        f'    pip install "{SAMPY_REQUIREMENT}"\n'
        "See the ales-nrm README for details."
    )
