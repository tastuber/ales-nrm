"""Observing block and observation sequence management.

This module provides data structures for organizing ALES NRM
observations into observing blocks and calibration sequences. An
ObservingBlock represents a contiguous set of files from a single target
and configuration. An ObservingSequence groups multiple blocks into a
calibration sequence such as CAL-SCI-CAL.
"""

import datetime
import enum
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.io import fits

from ales_nrm.io.read_fits import read_cubes
from ales_nrm.utilities import (
    _mean_angle_deg,
    _parse_time_string_to_seconds,
    _parse_timestamps_to_seconds,
    _resolve_day_offsets,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from ales_nrm.nrm.mask import NRMMask
    from ales_nrm.observables import Observables

logger = logging.getLogger(__name__)

_PARA_KEY = "LBT_PARA"
_ALT_KEY = "LBT_ALT"
_TIME_KEY = "TIME-OBS"


def _parse_observation_date(
    value: "datetime.date | str | None",
) -> "datetime.date | None":
    """Parse an observation date from various input types.

    Args:
        value: A ``datetime.date``, an ISO format string
            (``'YYYY-MM-DD'``), or ``None``.

    Returns:
        A ``datetime.date`` object, or ``None`` if input is
        ``None``.

    Raises:
        TypeError: If value is not a supported type, or if a
            ``datetime.datetime`` is passed (only pure dates
            are accepted).
        ValueError: If string cannot be parsed as ISO date.
    """
    if value is None:
        return None
    if isinstance(value, datetime.datetime):
        raise TypeError(
            "observation_date must be a datetime.date, not "
            "datetime.datetime. Use value.date() to convert."
        )
    if isinstance(value, datetime.date):
        return value
    if isinstance(value, str):
        return datetime.date.fromisoformat(value)
    raise TypeError(
        f"observation_date must be a datetime.date, "
        f"ISO format string, or None; got {type(value).__name__}."
    )


def _mean_timestamp(timestamps: np.ndarray) -> str:
    """Compute the mean of TIME-OBS timestamp strings.

    Invalid entries are skipped. A midnight crossing within the
    timestamps is unwrapped, so the mean of ``23:59`` and ``00:01``
    is ``00:00``. Timestamps are assumed to be in chronological
    order.

    Args:
        timestamps: 1D object array of UT time strings.

    Returns:
        Mean timestamp as ``'HH:MM:SS.sss'``, rounded to whole
        milliseconds and taken modulo 24 h, or an empty string if
        no valid timestamps are present.
    """
    seconds = _parse_timestamps_to_seconds(timestamps)
    if seconds.size == 0:
        return ""
    ms = round(float(np.mean(seconds)) * 1000.0) % 86_400_000
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


class BlockType(enum.StrEnum):
    """Classification of an observing block.

    Members are strings: they compare equal to their values, and
    ``str()`` and f-strings give the value, e.g. ``"CAL"``.

    Attributes:
        SCI: Science target observation.
        CAL: Calibrator star observation.
    """

    SCI = "SCI"
    CAL = "CAL"


@dataclass
class ObservingBlock:
    """A contiguous set of ALES NRM observations (frames) of one target.

    It holds metadata describing the observations and, after loading,
    the data themselves.

    Attributes:
        block_type: Whether this is a science or calibrator block.
        target: Target name (e.g., ``'eps Hya'``, ``'FX CnC'``).
        directory: Path to the directory containing the FITS files.
        file_range: Optional tuple ``(start, end)`` of file numbers
            (inclusive). If ``None``, all matching files in the
            directory are loaded.
        prefix: Filename prefix for FITS file matching. Default is
            ``'cube_lm_'``.
        observation_date: UT date of the block's first valid
            timestamp, as a ``datetime.date``. For a block that
            crosses midnight this is the date before midnight; a
            block entirely after midnight needs the following
            date. Accepts a ``datetime.date`` object or an ISO
            format string (``'YYYY-MM-DD'``), which is
            automatically converted. Default is ``None`` (not
            specified).
            In an ``ObservingSequence``, the date before midnight
            may be given for all blocks; see
            ``ObservingSequence.resolve_observation_dates``.
        cubes: 4D numpy array of shape
            ``(n_files, n_wavelengths, ny, nx)`` after loading. ``None``
            before ``load()`` is called. After stacking, contains the
            stacked cubes.
        wavelengths: 1D numpy array of wavelengths in microns after
            loading. ``None`` before ``load()`` is called.
        file_numbers: 1D integer numpy array of file numbers after
            loading. ``None`` before ``load()`` is called. After
            stacking, contains the first file number of each stacking
            group as a representative identifier.
        headers: List of FITS headers after loading. ``None`` before
            ``load()`` is called. After stacking, contains the header of
            the first file in each stacking group.
        is_stacked: Whether the data has been stacked via
            ``stack_frames()``. Default is ``False``.
        stacking_groups: List of integer arrays after stacking, one per
            stacked cube, containing all file numbers that were combined
            into that cube. ``None`` before ``stack_frames()`` is
            called. Provides full traceability of which frames
            contributed to each stacked cube.
        stacking_method: The combination method used for stacking
            (``'median'`` or ``'mean'``). ``None`` before
            ``stack_frames()`` is called.
        complex_visibilities: 4D complex numpy array of shape
            ``(n_files, n_wavelengths, n_fft, n_fft)`` containing the
            complex Fourier transform for each frame and wavelength,
            zero-padded to ``n_fft`` pixels per axis, with zero
            frequency at center. ``None`` before
            ``compute_complex_visibilities()`` is called.
        power_spectra: 4D numpy array of shape
            ``(n_files, n_wavelengths, n_fft, n_fft)`` containing the
            power spectrum (|FFT|^2) for each frame and wavelength,
            zero-padded to ``n_fft`` pixels per axis, with zero
            frequency at center. ``None`` before
            ``compute_complex_visibilities(compute_power=True)`` or
            ``compute_power_spectra()`` are called.
        parallactic_angles: 1D numpy array of parallactic angles
            in degrees, one per frame (or per stacked cube after
            stacking). Extracted from the ``LBT_PARA`` FITS
            header keyword. ``None`` before ``load()`` is called.
            After stacking, contains the mean parallactic angle of
            each stacking group, unwrapped across ±180°.
        altitudes: 1D numpy array of telescope altitudes in
            degrees, one per frame (or per stacked cube after
            stacking). Extracted from the ``LBT_ALT`` FITS header
            keyword. ``None`` before ``load()`` is called. After
            stacking, contains the arithmetic mean altitude of
            each stacking group.
        timestamps: 1D numpy object array of UT time strings
            (``HH:MM`` or ``HH:MM:SS[.sss]``), one per frame (or
            per stacked cube after stacking). Extracted from the
            ``TIME-OBS`` FITS header keyword; missing or invalid
            values are stored as empty strings with a warning.
            ``None`` before ``load()`` is called. After stacking,
            contains the mean of the valid timestamps of each
            stacking group, unwrapped across midnight and rounded
            to milliseconds; a group without valid entries gets an
            empty string. Frames within a group are assumed to be
            in chronological order.
    """

    block_type: BlockType
    target: str
    directory: str | Path
    file_range: tuple[int, int] | None = None
    prefix: str = "cube_lm_"
    observation_date: datetime.date | None = field(default=None)
    cubes: np.ndarray | None = field(default=None, repr=False)
    wavelengths: np.ndarray | None = field(
        default=None,
        repr=False,
    )
    file_numbers: np.ndarray | None = field(
        default=None,
        repr=False,
    )
    headers: list[fits.Header] | None = field(
        default=None,
        repr=False,
    )
    is_stacked: bool = field(default=False, repr=True)
    stacking_groups: list[np.ndarray] | None = field(
        default=None,
        repr=False,
    )
    stacking_method: str | None = field(
        default=None,
        repr=False,
    )
    complex_visibilities: np.ndarray | None = field(
        default=None,
        repr=False,
    )
    power_spectra: np.ndarray | None = field(
        default=None,
        repr=False,
    )
    parallactic_angles: np.ndarray | None = field(
        default=None,
        repr=False,
    )
    altitudes: np.ndarray | None = field(
        default=None,
        repr=False,
    )
    timestamps: np.ndarray | None = field(
        default=None,
        repr=False,
    )
    observables: "dict[str, Observables]" = field(
        default_factory=dict, repr=False
    )
    _raw_extraction: dict[str, dict[str, str | dict]] | None = field(
        default=None,
        repr=False,
    )

    def __post_init__(self):
        """Validate inputs after initialization."""
        self.directory = Path(self.directory)

        if not isinstance(self.block_type, BlockType):
            self.block_type = BlockType(self.block_type)

        if self.file_range is not None:
            start, end = self.file_range
            if start > end:
                raise ValueError(
                    f"file_range start ({start}) must be <= end ({end})."
                )

        self.observation_date = _parse_observation_date(self.observation_date)

    @property
    def n_files(self) -> int | None:
        """Number of loaded files, or None if not loaded."""
        if self.cubes is None:
            return None
        return self.cubes.shape[0]

    @property
    def is_loaded(self) -> bool:
        """Whether data has been loaded into this block."""
        return self.cubes is not None

    def _validate_loaded_files(self) -> None:
        """Check loaded files against the expected file range.

        Issues warnings if the number of loaded files does not match
        the expected count from ``file_range``, or if any expected
        file numbers are missing.

        This method is called automatically by ``load()`` and does
        nothing if ``file_range`` is ``None``.
        """
        if self.file_range is None:
            return

        start, end = self.file_range
        expected_count = end - start + 1
        expected_numbers = set(range(start, end + 1))
        loaded_numbers = set(self.file_numbers.tolist())

        if self.n_files != expected_count:
            warnings.warn(
                f"Block '{self.target}' "
                f"({self.block_type.value}): "
                f"expected {expected_count} files from "
                f"range {start}–{end}, but loaded "
                f"{self.n_files}.",
                stacklevel=3,
            )

        missing = expected_numbers - loaded_numbers
        if missing:
            missing_sorted = sorted(missing)
            warnings.warn(
                f"Block '{self.target}' "
                f"({self.block_type.value}): "
                f"missing file numbers: "
                f"{missing_sorted}.",
                stacklevel=3,
            )

    def _extract_header_metadata(self) -> None:
        """Extract metadata from FITS headers.

        Reads ``LBT_PARA``, ``LBT_ALT``, and ``TIME-OBS`` from each
        header. Issues a warning and stores NaN (for numeric keywords)
        or an empty string (for ``TIME-OBS``) if a keyword is missing
        or invalid. A ``TIME-OBS`` value is valid if it parses as
        ``HH:MM`` or ``HH:MM:SS[.sss]``.
        """
        n = len(self.headers)
        angles = np.empty(n, dtype=np.float64)
        alts = np.empty(n, dtype=np.float64)
        times = np.empty(n, dtype=object)

        for i, header in enumerate(self.headers):
            # Parallactic angle.
            if _PARA_KEY not in header:
                warnings.warn(
                    f"Block '{self.target}' "
                    f"({self.block_type.value}): "
                    f"file {self.file_numbers[i]} missing "
                    f"'{_PARA_KEY}' keyword. "
                    f"Setting parallactic angle to NaN.",
                    stacklevel=2,
                )
                angles[i] = np.nan
            else:
                try:
                    angles[i] = float(header[_PARA_KEY])
                except (ValueError, TypeError):
                    warnings.warn(
                        f"Block '{self.target}' "
                        f"({self.block_type.value}): "
                        f"file {self.file_numbers[i]} has "
                        f"invalid '{_PARA_KEY}' value "
                        f"'{header[_PARA_KEY]}'. "
                        f"Setting parallactic angle to NaN.",
                        stacklevel=2,
                    )
                    angles[i] = np.nan

            # Altitude.
            if _ALT_KEY not in header:
                warnings.warn(
                    f"Block '{self.target}' "
                    f"({self.block_type.value}): "
                    f"file {self.file_numbers[i]} missing "
                    f"'{_ALT_KEY}' keyword. "
                    f"Setting altitude to NaN.",
                    stacklevel=2,
                )
                alts[i] = np.nan
            else:
                try:
                    alts[i] = float(header[_ALT_KEY])
                except (ValueError, TypeError):
                    warnings.warn(
                        f"Block '{self.target}' "
                        f"({self.block_type.value}): "
                        f"file {self.file_numbers[i]} has "
                        f"invalid '{_ALT_KEY}' value "
                        f"'{header[_ALT_KEY]}'. "
                        f"Setting altitude to NaN.",
                        stacklevel=2,
                    )
                    alts[i] = np.nan

            # Timestamp.
            if _TIME_KEY not in header:
                warnings.warn(
                    f"Block '{self.target}' "
                    f"({self.block_type.value}): "
                    f"file {self.file_numbers[i]} missing "
                    f"'{_TIME_KEY}' keyword. "
                    f"Setting timestamp to empty string.",
                    stacklevel=2,
                )
                times[i] = ""
            else:
                value = str(header[_TIME_KEY])
                try:
                    _parse_time_string_to_seconds(value)
                except ValueError:
                    warnings.warn(
                        f"Block '{self.target}' "
                        f"({self.block_type.value}): "
                        f"file {self.file_numbers[i]} has "
                        f"invalid '{_TIME_KEY}' value "
                        f"'{value}'. "
                        f"Setting timestamp to empty string.",
                        stacklevel=2,
                    )
                    value = ""
                times[i] = value

        self.parallactic_angles = angles
        self.altitudes = alts
        self.timestamps = times

    def load(self) -> None:
        """Load FITS cubes from disk into this block.

        Reads all files in ``directory`` matching the ``file_range`` and
        ``prefix``, and stores the results in ``cubes``,
        ``wavelengths``, ``file_numbers``, and ``headers``.

        If ``file_range`` is ``None``, all matching files in the
        directory are loaded.

        After loading, the file numbers and count are validated against
        ``file_range`` if it was specified. Warnings are issued for
        missing files or count mismatches.

        Raises:
            FileNotFoundError: If the directory does not exist or no
                matching files are found.
            ValueError: If cube dimensions or wavelength grids are
                inconsistent across files.
        """
        if self.file_range is not None:
            range_str = f"files {self.file_range[0]}–{self.file_range[1]}"
        else:
            range_str = "all files"

        logger.info(
            "Loading %s block '%s': %s from %s",
            self.block_type.value,
            self.target,
            range_str,
            self.directory,
        )

        (
            self.cubes,
            self.wavelengths,
            self.file_numbers,
            self.headers,
        ) = read_cubes(
            self.directory,
            file_range=self.file_range,
            prefix=self.prefix,
        )

        self._validate_loaded_files()
        self._extract_header_metadata()

        logger.info(
            "Loaded %s block '%s': %d cubes, shape=%s.",
            self.block_type.value,
            self.target,
            self.n_files,
            self.cubes.shape,
        )

    def _resolve_stacking_groups(
        self,
        group_size: int | None = None,
        groups: list[list[int]] | None = None,
        remainder: str = "discard",
    ) -> list[np.ndarray]:
        """Build stacking groups from group_size or explicit groups.

        Args:
            group_size: Number of consecutive frames per group.
            groups: Explicit list of file number groups.
            remainder: How to handle leftover frames when using
                ``group_size``. ``'discard'`` (default) drops them,
                ``'keep'`` includes them as a smaller group, ``'add'``
                appends them to the last complete group.

        Returns:
            List of 1D integer arrays, each containing the file numbers
            for one stacking group.

        Raises:
            ValueError: If arguments are invalid or file numbers in
                ``groups`` are not found in the loaded data.
        """
        if (group_size is None) == (groups is None):
            raise ValueError(
                "Specify exactly one of 'group_size' or 'groups'."
            )

        if group_size is not None:
            if group_size < 1:
                raise ValueError(f"group_size must be >= 1, got {group_size}.")
            if remainder not in ("discard", "keep", "add"):
                raise ValueError(
                    f"remainder must be 'discard', 'keep', or "
                    f"'add', got '{remainder}'."
                )

            n = self.n_files
            n_complete = n // group_size
            leftover = n % group_size

            resolved = []
            for i in range(n_complete):
                start = i * group_size
                end = start + group_size
                resolved.append(self.file_numbers[start:end].copy())

            if leftover > 0:
                leftover_fnums = self.file_numbers[n_complete * group_size :]
                if remainder == "keep":
                    resolved.append(leftover_fnums.copy())
                    logger.info(
                        "Keeping remainder: last group has "
                        "%d frames (less than group_size=%d).",
                        leftover,
                        group_size,
                    )
                elif remainder == "add":
                    if not resolved:
                        resolved.append(leftover_fnums.copy())
                        logger.info(
                            "No complete groups; single group of %d frames.",
                            leftover,
                        )
                    else:
                        resolved[-1] = np.concatenate(
                            [resolved[-1], leftover_fnums]
                        )
                        logger.info(
                            "Added %d remainder frames to last "
                            "group (now %d frames).",
                            leftover,
                            len(resolved[-1]),
                        )
                else:
                    logger.info(
                        "Discarding %d remainder frames: %s.",
                        leftover,
                        leftover_fnums.tolist(),
                    )

            return resolved

        # Explicit groups: validate file numbers.
        loaded_set = set(self.file_numbers.tolist())
        resolved = []
        for group in groups:
            arr = np.array(group, dtype=int)
            missing = set(arr.tolist()) - loaded_set
            if missing:
                raise ValueError(
                    f"File numbers {sorted(missing)} in "
                    f"stacking group are not loaded in "
                    f"block '{self.target}'."
                )
            resolved.append(arr)
        return resolved

    def stack_frames(
        self,
        group_size: int | None = None,
        groups: list[list[int]] | None = None,
        method: str = "median",
        remainder: str = "discard",
        center: bool = False,
        center_kwargs: dict | None = None,
    ) -> None:
        """Stack frames within this block, replacing loaded data.

        Combines multiple frames into fewer stacked cubes. The stacked
        data replaces the original data in ``cubes``, ``file_numbers``,
        ``headers``, ``parallactic_angles``, ``altitudes``, and
        ``timestamps``. The attribute ``stacking_groups`` records which
        file numbers were combined into each resulting cube.

        If ``observation_date`` is set and stacking moves the first
        valid timestamp past midnight, the date is advanced by one
        day, so that it remains the UT date of the first valid
        timestamp.

        Frames can be grouped either by specifying a fixed
        ``group_size`` (stack every N consecutive frames) or by
        providing explicit ``groups`` of file numbers.

        Args:
            group_size: Number of consecutive frames per stacking group.
                Cannot be used together with ``groups``.
            groups: List of lists, where each inner list contains file
                numbers to stack together. Cannot be used together with
                ``group_size``.
            method: Combination method. ``'median'`` (default) or
                ``'mean'``.
            remainder: How to handle leftover frames when the total
                number of frames is not evenly divisible by
                ``group_size``. ``'discard'`` (default) drops leftover
                frames. ``'keep'`` stacks them into a smaller final
                group. ``'add'`` appends them to the last complete
                group. Ignored when using explicit ``groups``.
            center: If ``True``, center frames before stacking. Each
                wavelength slice is centered independently to account
                for ALES chromatic PSF position shifts.
            center_kwargs: Optional dictionary of keyword arguments
                passed to the centering function. Supported keys include
                ``n_wave_sum`` (number of adjacent wavelength slices to
                sum before centroiding, default 1) and ``cutout_size``
                (side length of the Gaussian fitting cutout, default 5).
                Ignored if ``center=False``.

        Raises:
            RuntimeError: If data has not been loaded, or if data has
                already been stacked.
            ValueError: If arguments are invalid, if ``method`` is not
                recognized, or if file numbers in ``groups`` are not
                found in the loaded data.
        """
        if not self.is_loaded:
            raise RuntimeError(
                f"Block '{self.target}' "
                f"({self.block_type.value}) has not been "
                f"loaded. Call load() first."
            )

        if self.is_stacked:
            raise RuntimeError(
                f"Block '{self.target}' "
                f"({self.block_type.value}) has already "
                f"been stacked. Reload data to re-stack."
            )

        if center:
            from ales_nrm.centering import center_cubes

            if center_kwargs is None:
                center_kwargs = {}

            logger.info(
                "Centering %d frames before stacking (center_kwargs=%s).",
                self.cubes.shape[0],
                center_kwargs,
            )
            self.cubes, centering_shifts = center_cubes(
                self.cubes,
                **center_kwargs,
            )
            logger.info(
                "Centering complete. Mean abs shift: dy=%.3f, dx=%.3f.",
                np.mean(np.abs(centering_shifts[:, :, 0])),
                np.mean(np.abs(centering_shifts[:, :, 1])),
            )

        if method not in ("median", "mean"):
            raise ValueError(
                f"Unknown stacking method '{method}'. Use 'median' or 'mean'."
            )

        combine_func = np.median if method == "median" else np.mean

        resolved_groups = self._resolve_stacking_groups(
            group_size=group_size,
            groups=groups,
            remainder=remainder,
        )

        if not resolved_groups:
            raise ValueError(
                "No stacking groups could be formed. "
                "Check group_size relative to the number "
                "of loaded frames."
            )

        # Build index mapping from file number to cube index.
        fnum_to_idx = {int(fn): i for i, fn in enumerate(self.file_numbers)}

        n_groups = len(resolved_groups)
        cube_shape = self.cubes.shape[1:]
        stacked = np.empty(
            (n_groups, *cube_shape),
            dtype=self.cubes.dtype,
        )
        new_file_numbers = np.empty(n_groups, dtype=int)
        new_headers = []
        stacking_groups = []
        new_parallactic_angles = np.empty(n_groups, dtype=np.float64)
        new_altitudes = np.empty(n_groups, dtype=np.float64)
        new_timestamps = np.empty(n_groups, dtype=object)

        for g, group_fnums in enumerate(resolved_groups):
            indices = np.array([fnum_to_idx[int(fn)] for fn in group_fnums])
            stacked[g] = combine_func(
                self.cubes[indices],
                axis=0,
            )
            new_file_numbers[g] = group_fnums[0]
            new_headers.append(self.headers[indices[0]])
            stacking_groups.append(group_fnums.copy())
            new_parallactic_angles[g] = _mean_angle_deg(
                self.parallactic_angles[indices]
            )
            new_altitudes[g] = np.mean(self.altitudes[indices])
            new_timestamps[g] = _mean_timestamp(self.timestamps[indices])

        if self.observation_date is not None:
            old_seconds = _parse_timestamps_to_seconds(self.timestamps)
            new_seconds = _parse_timestamps_to_seconds(new_timestamps)
            if (
                new_seconds.size > 0
                and new_seconds[0] - old_seconds[0] < -43200.0
            ):
                old_date = self.observation_date
                self.observation_date = old_date + datetime.timedelta(days=1)
                logger.info(
                    "Advanced observation_date of %s block '%s' from "
                    "%s to %s: first stacked timestamp is past midnight.",
                    self.block_type.value,
                    self.target,
                    old_date.isoformat(),
                    self.observation_date.isoformat(),
                )

        n_original = self.cubes.shape[0]
        self.cubes = stacked
        self.file_numbers = new_file_numbers
        self.headers = new_headers
        self.is_stacked = True
        self.stacking_groups = stacking_groups
        self.stacking_method = method
        self.parallactic_angles = new_parallactic_angles
        self.altitudes = new_altitudes
        self.timestamps = new_timestamps

        logger.info(
            "Stacked %s block '%s': %d frames -> "
            "%d stacked cubes (method='%s', remainder='%s').",
            self.block_type.value,
            self.target,
            n_original,
            n_groups,
            method,
            remainder,
        )

    def summary(self) -> str:
        """Return a one-line summary of this block's state.

        Returns:
            String describing block type, target, and current
            data state including loading and stacking info.
        """
        parts = [f"{self.block_type.value} '{self.target}'"]

        if self.observation_date is not None:
            parts.append(f"[{self.observation_date.isoformat()}]")

        if not self.is_loaded:
            if self.file_range is not None:
                expected = self.file_range[1] - self.file_range[0] + 1
                parts.append(
                    f"files {self.file_range[0]}"
                    f"–{self.file_range[1]}"
                    f" ({expected} files expected,"
                    f" not loaded)"
                )
            else:
                parts.append("all files (file count unknown, not loaded)")
            return " ".join(parts)

        if not self.is_stacked:
            if self.file_range is not None:
                expected = self.file_range[1] - self.file_range[0] + 1
                parts.append(
                    f"{self.n_files}/{expected} files loaded/expected"
                )
            else:
                parts.append(f"{self.n_files} files loaded")
        else:
            # Stacked state.
            group_sizes = [len(g) for g in self.stacking_groups]
            if len(set(group_sizes)) == 1:
                group_desc = (
                    f"{len(group_sizes)} cubes from groups of {group_sizes[0]}"
                )
            else:
                group_desc = (
                    f"{len(group_sizes)} cubes from groups of {group_sizes}"
                )
            parts.append(
                f"stacked ({group_desc}, method='{self.stacking_method}')"
            )

        if self.observables:
            labels = list(self.observables.keys())
            parts.append(f"observables: {labels}")

        return " ".join(parts)

    def compute_complex_visibilities(
        self,
        n_fft: int = 501,
        compute_power: bool = True,
    ) -> None:
        """Compute complex visibilities for all frames.

        Computes the Fourier transform of each 2D wavelength slice with
        pre- and post-fftshift for correct phase reference at image
        center. The input image is zero-padded to ``n_fft x n_fft``
        pixels before the FFT, increasing the sampling density in the
        Fourier (u,v) plane.

        Args:
            n_fft: Size of the zero-padded array along each spatial axis
                before computing the FFT. Must be >= max(ny, nx). Forced
                to odd via ``ensure_odd`` to guarantee a unique center
                pixel. Default is 501.
            compute_power: If True (default), also compute and store the
                power spectrum as |FFT|^2.

        Raises:
            RuntimeError: If data has not been loaded.
            ValueError: If n_fft is smaller than the spatial dimensions
                of the loaded cubes.
        """
        if not self.is_loaded:
            raise RuntimeError(
                f"Block '{self.target}' "
                f"({self.block_type.value}) has not been "
                f"loaded. Call load() first."
            )

        from ales_nrm.utilities import ensure_odd

        n_files, n_wav, ny, nx = self.cubes.shape
        n_fft = ensure_odd(n_fft)

        if n_fft < max(ny, nx):
            raise ValueError(
                f"n_fft ({n_fft}) must be >= max(ny, nx) = {max(ny, nx)}."
            )

        self.complex_visibilities = np.empty(
            (n_files, n_wav, n_fft, n_fft),
            dtype=np.complex128,
        )

        # Compute symmetric padding for each spatial axis.
        pad_y = n_fft - ny
        pad_x = n_fft - nx
        pad_before_y = pad_y // 2
        pad_after_y = pad_y - pad_before_y
        pad_before_x = pad_x // 2
        pad_after_x = pad_x - pad_before_x
        pad_width = (
            (pad_before_y, pad_after_y),
            (pad_before_x, pad_after_x),
        )

        for f in range(n_files):
            for w in range(n_wav):
                padded = np.pad(
                    self.cubes[f, w],
                    pad_width=pad_width,
                    mode="constant",
                    constant_values=0,
                )

                self.complex_visibilities[f, w] = np.fft.fftshift(
                    np.fft.fft2(np.fft.fftshift(padded))
                )

        logger.info(
            "Computed complex visibilities for %s block "
            "'%s': shape=%s (zero-padded from %dx%d to "
            "%dx%d).",
            self.block_type.value,
            self.target,
            self.complex_visibilities.shape,
            ny,
            nx,
            n_fft,
            n_fft,
        )

        if compute_power:
            self.power_spectra = np.abs(self.complex_visibilities) ** 2
            logger.info(
                "Computed power spectra for %s block '%s': shape=%s.",
                self.block_type.value,
                self.target,
                self.power_spectra.shape,
            )

    def compute_power_spectra(self, n_fft: int = 501) -> None:
        """Compute power spectra from complex visibilities.

        If complex visibilities have not been computed, calls
        ``compute_complex_visibilities()`` first with the given
        ``n_fft``.

        Args:
            n_fft: Size of the zero-padded FFT. Only used if complex
                visibilities have not yet been computed. Default is 501.

        Raises:
            RuntimeError: If data has not been loaded.
        """
        if not self.is_loaded:
            raise RuntimeError(
                f"Block '{self.target}' "
                f"({self.block_type.value}) has not been "
                f"loaded. Call load() first."
            )

        if self.complex_visibilities is None:
            self.compute_complex_visibilities(n_fft=n_fft, compute_power=True)
        else:
            self.power_spectra = np.abs(self.complex_visibilities) ** 2
            logger.info(
                "Computed power spectra for %s block '%s': shape=%s.",
                self.block_type.value,
                self.target,
                self.power_spectra.shape,
            )

    def extract_observables(
        self,
        mask: "NRMMask",
        label: str = "raw",
        backend: str = "sampy",
        **backend_kwargs: Any,
    ) -> None:
        """Extract interferometric observables.

        Dispatches to the appropriate extraction backend, populates an
        ``Observables`` instance, and stores it in
        ``self.observables[label]``. The raw backend result is stored in
        ``self._raw_extraction[label]["result"]``, and the backend name
        in ``self._raw_extraction[label]["backend"]``.

        Multiple extractions can coexist under different labels
        (e.g., ``'raw'``, ``'calibrated'``, ``'calibrated_method1'``).

        Args:
            mask: NRMMask instance providing hole geometry for
                baseline/triangle construction and station definitions.
            label: Key under which to store the resulting
                ``Observables`` in ``self.observables``.
                Default is ``'raw'``.
            backend: Extraction backend name. Currently
                supported: ``'sampy'``.
            **backend_kwargs: Backend-specific keyword arguments passed
                directly to the backend extraction function.

        Backend-specific kwargs for ``backend='sampy'``:
            mask_dirs (dict[float, Path]): Required. Mapping
                wavelength (µm) → SAMpy mask coordinate directory.
                Typically the return value of ``setup_sampy_coords``.
            extract_cp (bool): Extract closure phases. Default True.
            extract_vis2 (bool): Extract squared visibilities.
                Default True.
            extract_compl_vis (bool): Extract complex visibilities.
                Default True.
            wl_indices (tuple[int, int] | None): Slice of wavelength
                channels (start inclusive, stop exclusive).
                Default None (all).
            nx (int): FFT grid x-size for SAMpy. Default 501.
            ny (int): FFT grid y-size for SAMpy. Default 501.
            display (bool): Show SAMpy diagnostic plots. Default False.

        Raises:
            RuntimeError: If data has not been loaded.
            ValueError: If backend is not recognized.
        """
        if not self.is_loaded:
            raise RuntimeError(
                f"Block '{self.target}' "
                f"({self.block_type.value}) has not been "
                f"loaded. Call load() first."
            )

        if backend == "sampy":
            from ales_nrm.sampy_interface.extract import (
                build_observables_from_sampy,
            )
            from ales_nrm.sampy_interface.extract import (
                extract_observables as _sampy_extract,
            )

            raw_result = _sampy_extract(self, **backend_kwargs)
            obs = build_observables_from_sampy(self, mask, raw_result)
        else:
            raise ValueError(
                f"Unknown extraction backend '{backend}'. Supported: 'sampy'."
            )

        # Store raw result for investigative access
        if self._raw_extraction is None:
            self._raw_extraction = {}
        self._raw_extraction[label] = {
            "backend": backend,
            "result": raw_result,
        }

        # Store Observables under label
        self.observables[label] = obs

        logger.info(
            "Extracted observables for %s block '%s' "
            "stored under label '%s' (backend='%s').",
            self.block_type.value,
            self.target,
            label,
            backend,
        )

    def calibrate_observables(
        self,
        calibrator_blocks: "ObservingBlock | list[ObservingBlock]",
        *,
        source_label: str = "raw",
        output_label: str = "calibrated",
        calibrate: set[str] | None = None,
        backend: str = "sampy",
        scatter_blocks: "list[ObservingBlock] | None" = None,
        scatter_label: str = "raw",
        **backend_kwargs: Any,
    ) -> None:
        """Calibrate this block's observables against calibrators.

        Dispatches to the appropriate calibration backend to remove
        instrumental systematics from closure phases (subtractively),
        squared visibilities (divisively), visibility phases
        (subtractively), and visibility amplitudes (divisively). The
        calibrated result is stored under ``output_label`` in
        ``self.observables``.

        Optionally, the propagated uncertainties can be replaced by
        the scatter (standard deviation) of raw observables across
        a set of ``scatter_blocks``. This provides a conservative
        uncertainty estimate based on the block-to-block variability
        of calibrator observations, independent of frame-level noise.

        Args:
            calibrator_blocks: One or more ObservingBlocks to
                use as calibrators. Each must have an
                extraction under ``source_label``.
            source_label: Label under which raw extractions
                are stored on both this block and the
                calibrator blocks. Default ``'raw'``.
            output_label: Label under which to store the
                calibrated ``Observables``. Default
                ``'calibrated'``.
            calibrate: Set of observable keys to calibrate. Valid keys
                are ``'t3phi'``, ``'vis2'``, ``'visphi'``, and
                ``'visamp'``. ``None`` (default) calibrates all four.
                Empty set raises ``ValueError``.
            backend: Calibration backend name. Supported:
                ``'sampy'``, ``'native'``.
            scatter_blocks: Optional list of ObservingBlocks
                whose raw observables provide a scatter-based
                uncertainty estimate. When provided (native
                backend only), the uncertainties on the
                calibrated output are overwritten with the
                standard deviation across these blocks.
                Requires at least 2 blocks.
            scatter_label: Label under which to find
                observables on each scatter block. Default
                ``'raw'``.
            **backend_kwargs: Backend-specific keyword
                arguments passed directly to the backend
                calibration function.

        Backend-specific kwargs for ``backend='sampy'``:
            poly_order (int): Polynomial order for temporal
                calibration. 0 = constant, 1 = linear,
                2 = quadratic, 3 = cubic, etc.
                Default 1.
            display (bool): Show SAMpy calibration diagnostic
                plots. Default False.
            suppress_sampy_prints (bool): If True (default),
                suppress stdout print statements from SAMpy's
                ``polynomial_calibrate``.

        Backend-specific kwargs for ``backend='native'``:
            method (str): Calibration model. ``'constant'``
                (zeroth-order) or ``'linear'`` (first-order).
                Default ``'constant'``.

        Raises:
            RuntimeError: If this block has not been loaded.
            ValueError: If backend is not recognized, if
                ``calibrate`` contains invalid keys, if
                ``calibrate`` is an empty set, or if
                ``scatter_blocks`` is used with a non-native
                backend.
        """
        if not self.is_loaded:
            raise RuntimeError(
                f"Block '{self.target}' "
                f"({self.block_type.value}) has not been "
                f"loaded. Call load() first."
            )

        # Validate scatter_blocks + backend combination
        if scatter_blocks is not None and backend != "native":
            raise ValueError(
                "scatter_blocks is only supported with backend='native'."
            )

        # Normalize to list
        if not isinstance(calibrator_blocks, list):
            calibrator_blocks = [calibrator_blocks]

        # Resolve calibrate set
        from ales_nrm.calibrate import _resolve_calibrate_set

        calibrate_set = _resolve_calibrate_set(calibrate)

        if backend == "sampy":
            from ales_nrm.sampy_interface.calibrate import (
                _SUPPORTED_OBSERVABLES,
                calibrate_block,
            )

            # Warn if unsupported observables requested
            unsupported = calibrate_set - _SUPPORTED_OBSERVABLES
            if unsupported:
                warnings.warn(
                    "SAMpy backend does not support calibrating "
                    f"{sorted(unsupported)}. These will be skipped.",
                    UserWarning,
                    stacklevel=2,
                )

            # Translate to SAMpy's parameters
            cal_obs = calibrate_block(
                self,
                calibrator_blocks,
                source_label=source_label,
                calibrate_cp="t3phi" in calibrate_set,
                calibrate_vis2="vis2" in calibrate_set,
                **backend_kwargs,
            )
        elif backend == "native":
            from ales_nrm.calibrate import (
                calibrate_block as _native_cal,
            )

            cal_obs = _native_cal(
                self,
                calibrator_blocks,
                source_label=source_label,
                calibrate=calibrate_set,
                **backend_kwargs,
            )

            # Apply scatter-based uncertainties if requested
            if scatter_blocks is not None:
                from ales_nrm.calibrate import (
                    compute_scatter_uncertainties,
                )

                compute_scatter_uncertainties(
                    cal_obs,
                    scatter_blocks,
                    scatter_label=scatter_label,
                    calibrate=calibrate_set,
                )
        else:
            raise ValueError(
                f"Unknown calibration backend '{backend}'. "
                f"Supported: 'sampy', 'native'."
            )

        self.observables[output_label] = cal_obs

        logger.info(
            "Calibrated %s block '%s' stored under '%s' (backend='%s').",
            self.block_type.value,
            self.target,
            output_label,
            backend,
        )

    def save_oifits(
        self,
        output_dir: str | Path,
        label: str | None = None,
        *,
        filename: str | None = None,
        overwrite: bool = False,
    ) -> list[Path]:
        """Save observables to OIFITS2 files.

        If label is None, writes one OIFITS file per label present
        in self.observables. If a specific label is given, writes
        only that single Observables.

        Args:
            output_dir: Directory for output files.
            label: Specific label to save. If None, saves all
                labels (one file each).
            filename: Explicit filename (only valid when saving
                a single label). If None, auto-generated.
            overwrite: Overwrite existing files.

        Returns:
            List of Paths to written files.

        Raises:
            KeyError: If a specific label is given but not found
                in self.observables.
            ValueError: If filename is specified but label is
                None and multiple labels exist (ambiguous).
        """
        from ales_nrm.io.oifits import (
            generate_oifits_filename,
            write_oifits,
        )

        if label is not None:
            if label not in self.observables:
                raise KeyError(
                    f"Label '{label}' not found in "
                    f"observables for block '{self.target}'. "
                    f"Available: {list(self.observables.keys())}"
                )
            labels_to_save = [label]
        else:
            labels_to_save = list(self.observables.keys())

        if filename is not None and len(labels_to_save) > 1:
            raise ValueError(
                "Cannot specify filename when saving "
                "multiple labels. Either specify a label "
                "or omit filename."
            )

        output_dir = Path(output_dir)
        paths = []

        for lbl in labels_to_save:
            obs = self.observables[lbl]
            if filename is not None:
                fname = filename
            else:
                fname = generate_oifits_filename(obs, label=lbl)
            path = write_oifits(
                obs,
                output_dir,
                filename=fname,
                overwrite=overwrite,
            )
            paths.append(path)
            logger.info(
                "Saved OIFITS for %s block '%s' label '%s': %s",
                self.block_type.value,
                self.target,
                lbl,
                path,
            )

        return paths


@dataclass
class ObservingSequence:
    """An ordered sequence of blocks forming a calibration sequence.

    An ObservingSequence groups science and calibrator blocks into a
    sequence such as CAL1-SCI-CAL2 or SCI-CAL-SCI. The ordering
    reflects the time sequence of the observations, which is important
    for calibration interpolation.

    Observation dates of loaded, dated blocks are resolved across
    midnight when the sequence is created, by ``load_all()`` and by
    ``set_observation_date()``. The date before midnight may therefore
    be given for all blocks of a sequence that crosses midnight.

    Attributes:
        blocks: Ordered list of ObservingBlock objects.
        name: Optional descriptive name for this sequence
            (e.g., ``'eps Hya Nov 8 sequence 1'``).
    """

    blocks: list[ObservingBlock] = field(default_factory=list)
    name: str = ""

    def __post_init__(self) -> None:
        """Resolve observation dates of initially loaded blocks."""
        self.resolve_observation_dates()

    def resolve_observation_dates(self) -> None:
        """Advance observation dates of blocks after midnight.

        Compares the start times (date plus first valid timestamp)
        of dated, loaded blocks in sequence order. A block starting
        more than 12 h before the preceding one follows a midnight
        crossing; its date is advanced until this is no longer the
        case. Correct dates are left unchanged, repeated calls
        change nothing, and dates are never moved backwards. Blocks
        without a date or without valid timestamps are skipped.

        Called automatically on construction, by ``load_all()`` and
        by ``set_observation_date()``. Call it manually after adding
        loaded blocks or changing the dates of individual blocks.
        """
        offsets = _resolve_day_offsets(self.blocks)
        for block, days in zip(self.blocks, offsets, strict=True):
            if days == 0:
                continue
            old = block.observation_date
            block.observation_date = old + datetime.timedelta(days=int(days))
            logger.info(
                "Advanced observation_date of %s block '%s' from %s "
                "to %s (follows a midnight crossing).",
                block.block_type.value,
                block.target,
                old.isoformat(),
                block.observation_date.isoformat(),
            )

    @property
    def science_blocks(self) -> list[ObservingBlock]:
        """Return all science blocks in sequence order."""
        return [b for b in self.blocks if b.block_type == BlockType.SCI]

    @property
    def calibrator_blocks(self) -> list[ObservingBlock]:
        """Return all calibrator blocks in sequence order."""
        return [b for b in self.blocks if b.block_type == BlockType.CAL]

    @property
    def targets(self) -> list[str]:
        """Return unique target names in order of first appearance."""
        seen = set()
        result = []
        for block in self.blocks:
            if block.target not in seen:
                seen.add(block.target)
                result.append(block.target)
        return result

    @property
    def is_loaded(self) -> bool:
        """Whether all blocks have been loaded."""
        if not self.blocks:
            return False
        return all(b.is_loaded for b in self.blocks)

    def add_block(self, block: ObservingBlock) -> None:
        """Append a block to the observing sequence.

        Args:
            block: ObservingBlock to add.
        """
        self.blocks.append(block)
        logger.info(
            "Added %s block '%s' to sequence '%s'.",
            block.block_type.value,
            block.target,
            self.name,
        )

    def load_all(self) -> None:
        """Load all blocks not yet loaded, then resolve their dates."""
        logger.info(
            "Loading all %d blocks in sequence '%s'.",
            len(self.blocks),
            self.name,
        )
        for block in self.blocks:
            if not block.is_loaded:
                block.load()
        self.resolve_observation_dates()

    def set_observation_date(
        self,
        date: "datetime.date | str",
    ) -> None:
        """Set the observation date for all blocks in the sequence.

        The date before midnight may be given for a sequence that
        crosses midnight: dates of loaded blocks after the crossing
        are then advanced by ``resolve_observation_dates()``.

        Args:
            date: The UT observation date as a ``datetime.date``
                object or an ISO format string (``'YYYY-MM-DD'``).

        Raises:
            TypeError: If date is not a ``datetime.date`` or
                string.
            ValueError: If string cannot be parsed as ISO date.
        """
        parsed = _parse_observation_date(date)
        for block in self.blocks:
            block.observation_date = parsed
        logger.info(
            "Set observation_date=%s for all %d blocks in sequence '%s'.",
            parsed.isoformat(),
            len(self.blocks),
            self.name,
        )
        self.resolve_observation_dates()

    def get_blocks_by_target(
        self,
        target: str,
    ) -> list[ObservingBlock]:
        """Return all blocks matching a given target name.

        Args:
            target: Target name to filter by.

        Returns:
            List of matching blocks in sequence order.
        """
        return [b for b in self.blocks if b.target == target]

    def get_blocks_by_type(
        self,
        block_type: BlockType | str,
    ) -> list[ObservingBlock]:
        """Return all blocks matching a given type.

        Args:
            block_type: BlockType, or its string value (``'SCI'`` or
                ``'CAL'``), to filter by.

        Returns:
            List of matching blocks in sequence order.

        Raises:
            ValueError: If ``block_type`` is a string that is not a
                valid BlockType value.
        """
        if not isinstance(block_type, BlockType):
            block_type = BlockType(block_type)
        return [b for b in self.blocks if b.block_type == block_type]

    def summary(self) -> str:
        """Return a human-readable summary of the sequence.

        Returns:
            Multi-line string describing each block.
        """
        lines = [f"Sequence: {self.name or '(unnamed)'}"]
        lines.append(f"  Blocks: {len(self.blocks)}")
        lines.append(f"  Science blocks: {len(self.science_blocks)}")
        lines.append(f"  Calibrator blocks: {len(self.calibrator_blocks)}")
        lines.append(f"  Targets: {', '.join(self.targets)}")

        n_with_obs = sum(1 for b in self.blocks if b.observables)
        if n_with_obs > 0:
            lines.append(
                f"  Blocks with observables: {n_with_obs}/{len(self.blocks)}"
            )

        lines.append("")

        for i, block in enumerate(self.blocks):
            lines.append(f"  [{i}] {block.summary()}")

        return "\n".join(lines)

    def compute_all_complex_visibilities(
        self,
        n_fft: int = 501,
        compute_power: bool = True,
    ) -> None:
        """Compute complex visibilities for all loaded blocks.

        Args:
            n_fft: Size of the zero-padded FFT. Default is 501.
            compute_power: If True, also compute power spectra.
        """
        logger.info(
            "Computing complex visibilities for all %d "
            "blocks in sequence '%s' (n_fft=%d).",
            len(self.blocks),
            self.name,
            n_fft,
        )
        for block in self.blocks:
            if not block.is_loaded:
                logger.warning(
                    "Skipping unloaded block '%s'.",
                    block.target,
                )
                continue
            if block.complex_visibilities is None:
                block.compute_complex_visibilities(
                    n_fft=n_fft,
                    compute_power=compute_power,
                )

    def compute_all_power_spectra(self, n_fft: int = 501) -> None:
        """Compute power spectra for all loaded blocks.

        Args:
            n_fft: Size of the zero-padded FFT. Default is 501.
        """
        logger.info(
            "Computing power spectra for all %d blocks in sequence '%s'.",
            len(self.blocks),
            self.name,
        )
        for block in self.blocks:
            if not block.is_loaded:
                logger.warning(
                    "Skipping unloaded block '%s'.",
                    block.target,
                )
                continue
            if block.power_spectra is None:
                block.compute_power_spectra(n_fft=n_fft)

    def extract_all_observables(
        self,
        mask: "NRMMask",
        label: str = "raw",
        backend: str = "sampy",
        **backend_kwargs: Any,
    ) -> None:
        """Extract observables for all loaded blocks.

        Iterates over all blocks and calls ``extract_observables()`` on
        each loaded block that does not already have an entry under the
        given label.

        Args:
            mask: NRMMask instance providing hole geometry.
            label: Key under which to store each block's
                ``Observables``. Default is ``'raw'``.
            backend: Extraction backend name. Currently
                supported: ``'sampy'``.
            **backend_kwargs: Backend-specific keyword arguments passed
                to each block's ``extract_observables()`` method.

        Backend-specific kwargs for ``backend='sampy'``:
            mask_dirs (dict[float, Path]): Required. Mapping
                wavelength (µm) → SAMpy mask coordinate directory.
            extract_cp (bool): Default True.
            extract_vis2 (bool): Default True.
            extract_compl_vis (bool): Default True.
            wl_indices (tuple[int, int] | None): Default None (all).
            nx (int): Default 501.
            ny (int): Default 501.
            display (bool): Default False.
        """
        logger.info(
            "Extracting observables for all %d blocks "
            "in sequence '%s' (label='%s', "
            "backend='%s').",
            len(self.blocks),
            self.name,
            label,
            backend,
        )
        for block in self.blocks:
            if not block.is_loaded:
                logger.warning(
                    "Skipping unloaded block '%s'.",
                    block.target,
                )
                continue
            if label in block.observables:
                logger.info(
                    "Skipping block '%s': label '%s' already exists.",
                    block.target,
                    label,
                )
                continue
            block.extract_observables(
                mask=mask,
                label=label,
                backend=backend,
                **backend_kwargs,
            )

    def save_all_oifits(
        self,
        output_dir: str | Path,
        *,
        label: str | None = None,
        block_filter: "str | BlockType | None" = None,
        combine: bool = False,
        filename: str | None = None,
        overwrite: bool = False,
    ) -> list[Path]:
        """Save observables for blocks in the sequence to OIFITS2.

        If label is None, writes OIFITS files for all labels
        present on each matching block. If a specific label is
        given, writes only for that label (skipping blocks that
        lack it, with a warning).

        Args:
            output_dir: Directory for output files.
            label: Specific label to save. If None, saves all
                labels present on each block.
            block_filter: Filter blocks by BlockType or target
                name string. If None, processes all blocks.
            combine: If True, write all matching Observables
                (per label) into a single multi-block OIFITS
                file. If False (default), write one file per
                block per label.
            filename: Explicit filename. Only valid with
                ``combine=True`` and a single label. If None,
                auto-generated.
            overwrite: Overwrite existing files.

        Returns:
            List of Paths to written files.

        Raises:
            ValueError: If ``filename`` is given with
                ``combine=False``, or with ``combine=True``
                and more than one label.
        """
        if filename is not None and not combine:
            raise ValueError("filename is only valid with combine=True.")

        from ales_nrm.io.oifits import write_oifits

        output_dir = Path(output_dir)

        # Filter blocks
        blocks = self._filter_blocks(block_filter)

        if not combine:
            paths = []
            for block in blocks:
                if label is not None:
                    if label not in block.observables:
                        warnings.warn(
                            f"Block '{block.target}' "
                            f"({block.block_type.value}) "
                            f"does not have label '{label}'. "
                            f"Skipping.",
                            UserWarning,
                            stacklevel=2,
                        )
                        continue
                    block_paths = block.save_oifits(
                        output_dir,
                        label=label,
                        overwrite=overwrite,
                    )
                else:
                    if not block.observables:
                        continue
                    block_paths = block.save_oifits(
                        output_dir,
                        label=None,
                        overwrite=overwrite,
                    )
                paths.extend(block_paths)

            return paths

        # combine=True: collect observables grouped by label
        if label is not None:
            labels_to_combine = [label]
        else:
            labels_to_combine = []
            seen = set()
            for block in blocks:
                for lbl in block.observables:
                    if lbl not in seen:
                        seen.add(lbl)
                        labels_to_combine.append(lbl)

        if filename is not None and len(labels_to_combine) > 1:
            raise ValueError(
                "Cannot specify filename when combining "
                "multiple labels. Either specify a label "
                "or omit filename."
            )

        paths = []
        for lbl in labels_to_combine:
            obs_list = []
            for block in blocks:
                if lbl not in block.observables:
                    warnings.warn(
                        f"Block '{block.target}' "
                        f"({block.block_type.value}) "
                        f"does not have label '{lbl}'. "
                        f"Skipping.",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
                obs_list.append(block.observables[lbl])

            if not obs_list:
                continue

            path = write_oifits(
                obs_list,
                output_dir,
                filename=filename,
                overwrite=overwrite,
            )
            paths.append(path)
            logger.info(
                "Saved combined OIFITS for label '%s': %d blocks -> %s",
                lbl,
                len(obs_list),
                path,
            )

        return paths

    def plot_transfer_function(
        self,
        *,
        observable: str = "t3phi",
        label: str = "raw",
        wl_min: float | None = None,
        wl_max: float | None = None,
        use_flags: bool = True,
        **plot_kwargs: Any,
    ) -> "Figure":
        """Plot the band-averaged transfer function of this sequence.

        Thin wrapper around
        ``transfer_function.compute_band_averaged_series`` and
        ``transfer_function.plot_transfer_function``. The blocks of
        this sequence are used in their stored (chronological) order.

        Args:
            observable: Registry key: ``"t3phi"``, ``"t3amp"``,
                ``"vis2"``, ``"visamp"`` or ``"visphi"``.
            label: Key in ``block.observables``. Default ``"raw"``.
            wl_min: Lower wavelength bound in µm (inclusive).
                ``None`` means no lower bound.
            wl_max: Upper wavelength bound in µm (inclusive).
                ``None`` means no upper bound.
            use_flags: If True (default), flagged samples are
                excluded from the band averages.
            **plot_kwargs: Keyword arguments forwarded to
                ``transfer_function.plot_transfer_function``.

        Returns:
            The matplotlib figure.

        Raises:
            ValueError: Propagated from the compute or plot
                function, e.g. for an unknown observable, no usable
                data or invalid plot options.
        """
        from ales_nrm.transfer_function import (
            compute_band_averaged_series,
            plot_transfer_function,
        )

        series = compute_band_averaged_series(
            self,
            observable=observable,
            label=label,
            wl_min=wl_min,
            wl_max=wl_max,
            use_flags=use_flags,
        )
        return plot_transfer_function(series, **plot_kwargs)

    def _filter_blocks(
        self,
        block_filter: "str | BlockType | None",
    ) -> list[ObservingBlock]:
        """Filter blocks by type or target name.

        Args:
            block_filter: A BlockType, a string matching
                BlockType value, or a target name. None
                returns all blocks.

        Returns:
            Filtered list of blocks.
        """
        if block_filter is None:
            return list(self.blocks)

        if isinstance(block_filter, BlockType):
            return [b for b in self.blocks if b.block_type == block_filter]

        # Try as BlockType string first
        try:
            bt = BlockType(block_filter)
            return [b for b in self.blocks if b.block_type == bt]
        except ValueError:
            pass

        # Treat as target name
        return [b for b in self.blocks if b.target == block_filter]

    def __len__(self) -> int:
        """Return the number of blocks."""
        return len(self.blocks)

    def __getitem__(self, index: int) -> ObservingBlock:
        """Access a block by index."""
        return self.blocks[index]

    def __iter__(self):
        """Iterate over blocks in sequence order."""
        return iter(self.blocks)
