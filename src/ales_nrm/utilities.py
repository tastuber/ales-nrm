"""Shared utility functions for ales-nrm."""

import datetime
import warnings
from typing import TYPE_CHECKING

import numpy as np
from astropy.time import Time

if TYPE_CHECKING:
    from ales_nrm.observation import ObservingBlock


def ensure_odd(n: int) -> int:
    """Round up to the nearest odd integer if even.

    Args:
        n: Input integer.

    Returns:
        The input unchanged if odd, or ``n + 1`` if
        even.
    """
    return n if n % 2 == 1 else n + 1


def rotate_points_2d(
    points: np.ndarray,
    center: tuple[float, float],
    angle_deg: float,
) -> np.ndarray:
    """Rotate 2D points about a center.

    Applies a counter-clockwise rotation by the given angle around the
    specified center point.

    Args:
        points: Array of shape (N, 2) with coordinates. The two columns
            represent the first and second spatial axes respectively.
        center: (c0, c1) rotation origin, matching the axis order of
            points.
        angle_deg: Rotation angle in degrees (counter-clockwise
            positive).

    Returns:
        Rotated points, shape (N, 2).
    """
    angle_rad = np.radians(angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    d0 = points[:, 0] - center[0]
    d1 = points[:, 1] - center[1]

    rotated = np.empty_like(points)
    rotated[:, 0] = center[0] + d0 * cos_a - d1 * sin_a
    rotated[:, 1] = center[1] + d0 * sin_a + d1 * cos_a

    return rotated


def _mean_angle_deg(angles: np.ndarray) -> float:
    """Return the mean of angles that may cross +/-180 deg.

    Each angle is replaced by its difference to the first angle,
    wrapped to [-180, 180), and the arithmetic mean is taken. For
    angles without a wrap this equals ``np.mean`` up to rounding.
    The angles must span less than 180 deg. NaN propagates.

    Args:
        angles: Non-empty 1D array of angles in degrees.

    Returns:
        Mean angle in degrees, in (-180, 180] if it had to be
        wrapped; otherwise unchanged.
    """
    a = np.asarray(angles, dtype=float)
    ref = float(a[0])
    diff = (a - ref + 180.0) % 360.0 - 180.0
    mean = ref + float(np.mean(diff))
    if mean > 180.0:
        mean -= 360.0
    elif mean <= -180.0:
        mean += 360.0
    return mean


def _parse_time_string_to_seconds(time_str: str) -> float:
    """Parse a UT time string to seconds past midnight.

    Accepts ``HH:MM`` and ``HH:MM:SS[.sss]``; missing seconds count
    as 0. Values are not range-checked.

    Args:
        time_str: UT time string. Surrounding whitespace is ignored.

    Returns:
        Seconds past midnight.

    Raises:
        ValueError: If the string cannot be parsed.
    """
    parts = time_str.strip().split(":")
    if len(parts) < 2:
        raise ValueError(f"Invalid UT time string {time_str!r}.")
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2]) if len(parts) > 2 else 0.0
    return hours * 3600.0 + minutes * 60.0 + seconds


def _split_valid_timestamps(
    timestamps: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    """Select the valid entries of UT time strings.

    An entry is valid if ``_parse_time_string_to_seconds`` accepts
    it. Empty strings, the load-time placeholder for a missing or
    invalid ``TIME-OBS``, are skipped silently. Other invalid
    entries are skipped with a warning.

    Args:
        timestamps: 1D array of UT time strings.

    Returns:
        Tuple ``(valid, seconds)``: the valid entries in input
        order and their seconds past midnight as a 1D float array.
        Midnight crossings are not unwrapped.

    Raises:
        TypeError: If ``timestamps`` is not iterable.

    Warns:
        UserWarning: For each skipped non-empty entry.
    """
    valid: list[str] = []
    seconds: list[float] = []
    for entry in timestamps:
        text = str(entry)
        if not text.strip():
            continue
        try:
            seconds.append(_parse_time_string_to_seconds(text))
        except ValueError:
            warnings.warn(
                f"Skipping invalid UT timestamp {text!r}.",
                UserWarning,
                stacklevel=2,
            )
            continue
        valid.append(text)
    return valid, np.array(seconds, dtype=float)


def _parse_timestamps_to_seconds(timestamps: np.ndarray) -> np.ndarray:
    """Parse UT time strings to seconds, handling midnight crossing.

    Invalid entries are skipped as in ``_split_valid_timestamps``.
    If a midnight crossing is detected among the valid entries (a
    backward jump of more than 12 hours between consecutive
    entries), all subsequent entries are shifted by +86400 seconds.
    The timestamps are assumed to be in chronological order.

    Args:
        timestamps: 1D array of UT time strings.

    Returns:
        1D float array with one value per valid entry, possibly
        empty. Values may exceed 86400 for post-midnight entries.

    Raises:
        TypeError: If ``timestamps`` is not iterable.
    """
    _, seconds = _split_valid_timestamps(timestamps)
    for i in range(1, len(seconds)):
        if seconds[i] - seconds[i - 1] < -43200.0:  # jump back > 12h
            seconds[i:] += 86400.0
            break
    return seconds


def _compute_mean_mjd(
    observation_date: datetime.date | None,
    timestamps: np.ndarray,
) -> float | None:
    """Compute mean MJD from observation date and UT time strings.

    Invalid timestamps are skipped. A midnight crossing within the
    timestamps is unwrapped, so ``observation_date`` must be the UT
    date of the first valid timestamp.

    Args:
        observation_date: UT date of the first valid timestamp.
            None if unavailable.
        timestamps: 1D array of UT time strings.

    Returns:
        Mean MJD as float, or None if observation_date is None.

    Raises:
        ValueError: If ``observation_date`` is set but no valid
            timestamp is available.
    """
    if observation_date is None:
        return None

    seconds = _parse_timestamps_to_seconds(timestamps)
    if seconds.size == 0:
        raise ValueError(
            "Cannot compute the MJD for observation date "
            f"{observation_date.isoformat()}: no valid timestamps."
        )
    mean_seconds = float(np.mean(seconds))

    # Convert to days offset and remaining time
    days_offset = int(mean_seconds // 86400)
    remaining_seconds = mean_seconds - days_offset * 86400.0

    # Build datetime combining observation_date with mean time
    hours = int(remaining_seconds // 3600)
    remaining = remaining_seconds - hours * 3600
    minutes = int(remaining // 60)
    secs = remaining - minutes * 60
    whole_secs = int(secs)
    microsecs = int((secs - whole_secs) * 1e6)

    base_dt = datetime.datetime(
        year=observation_date.year,
        month=observation_date.month,
        day=observation_date.day,
        hour=hours,
        minute=minutes,
        second=whole_secs,
        microsecond=microsecs,
    )
    # Add any full-day offset (from midnight crossing)
    dt = base_dt + datetime.timedelta(days=days_offset)

    return float(Time(dt, scale="utc").mjd)


def _get_block_mean_time_seconds(block: "ObservingBlock") -> float:
    """Compute mean observation time in seconds for a block.

    Parses the block's timestamps, skipping invalid entries,
    handles midnight crossing, and returns the arithmetic mean in
    seconds since midnight (possibly exceeding 86400 for
    post-midnight observations).

    Args:
        block: A loaded ObservingBlock with timestamps.

    Returns:
        Mean time in seconds.

    Raises:
        ValueError: If no valid timestamps are available.
        TypeError: If ``block.timestamps`` is None.
    """
    seconds = _parse_timestamps_to_seconds(block.timestamps)
    if len(seconds) == 0:
        raise ValueError(f"Block '{block.target}' has no valid timestamps.")
    return float(np.mean(seconds))


def _get_block_times(
    blocks: list["ObservingBlock"],
) -> np.ndarray:
    """Get mean time in seconds for each block.

    Args:
        blocks: List of loaded ObservingBlocks.

    Returns:
        1D array of mean times in seconds, shape
        ``(n_blocks,)``.
    """
    times = np.empty(len(blocks))
    for i, block in enumerate(blocks):
        times[i] = _get_block_mean_time_seconds(block)
    return times


def _unwrap_times_circular(times: np.ndarray) -> np.ndarray:
    """Place block times on a common axis across one midnight.

    The times are taken modulo 24 h and sorted on the 24 h circle.
    The largest gap between neighbouring times is the period
    without observations. If it is not the gap across midnight,
    the observations cross midnight: the times below the gap lie
    after midnight and are shifted by +86400 s. The input order is
    irrelevant.

    Args:
        times: 1D array of block mean times in seconds, in any
            order. Values may exceed 86400.

    Returns:
        New 1D float array in input order, consistent with the
        chronological order of the blocks.

    Raises:
        ValueError: If the times span 12 h or more of the day, so
            that a midnight crossing cannot be located.
    """
    wrapped = np.mod(np.asarray(times, dtype=float), 86400.0)
    order = np.argsort(wrapped)
    ordered = wrapped[order]
    # Gap after each sorted time; the last gap wraps past midnight
    gaps = np.append(np.diff(ordered), ordered[0] + 86400.0 - ordered[-1])
    largest = int(np.argmax(gaps))
    if gaps[largest] <= 43200.0:
        raise ValueError(
            "Cannot order the block times across midnight: they span "
            "12 h or more of the day. Set observation_date on all "
            "blocks."
        )
    result = wrapped.copy()
    if largest < ordered.size - 1:
        # Times up to the gap follow midnight
        result[order[: largest + 1]] += 86400.0
    return result


def _get_calibration_times(
    sci_block: "ObservingBlock",
    cal_blocks: list["ObservingBlock"],
) -> tuple[float, np.ndarray]:
    """Return science and calibrator times on a common time axis.

    Block mean times are computed per block and are therefore
    relative to different midnights if the blocks lie on both
    sides of one. They are placed on a common axis as follows; the
    order of ``cal_blocks`` is irrelevant.

    - If every block has a ``datetime.date`` as
      ``observation_date``, each time is offset by its date
      relative to the earliest date. This is exact for any span.
    - Otherwise, the times are unwrapped on the 24 h circle (see
      ``_unwrap_times_circular``), which requires the blocks to
      span less than 12 h.

    Args:
        sci_block: Science block.
        cal_blocks: Calibrator blocks, in any order.

    Returns:
        Tuple ``(sci_time, cal_times)`` in seconds: the science
        time and a 1D array with one time per calibrator, in the
        order of ``cal_blocks``.

    Raises:
        ValueError: If a block has no valid timestamps, or if
            dates are missing and the blocks span 12 h or more.
        TypeError: If a block's ``timestamps`` is None.

    Warns:
        UserWarning: If dated blocks span more than 12 h, which
            usually indicates a wrong ``observation_date``.
    """
    blocks = [sci_block, *cal_blocks]
    means = _get_block_times(blocks)
    dates = [block.observation_date for block in blocks]
    if all(isinstance(date, datetime.date) for date in dates):
        reference = min(dates)
        days = np.array([(date - reference).days for date in dates])
        times = days * 86400.0 + means
        span = float(times.max() - times.min())
        if span > 43200.0:
            warnings.warn(
                f"Science and calibrator blocks span {span / 3600.0:.1f} "
                "h, more than 12 h. Check their observation_date; a "
                "block entirely after midnight needs the following "
                "date.",
                UserWarning,
                stacklevel=3,
            )
    else:
        times = _unwrap_times_circular(means)
    return float(times[0]), times[1:]


def _resolve_day_offsets(blocks: list["ObservingBlock"]) -> np.ndarray:
    """Return day offsets that make dated block starts chronological.

    For each block with a ``datetime.date`` and at least one valid
    timestamp, the start time is the block's date (relative to the
    first such block) plus its first valid timestamp. A block
    starting more than 12 h before the preceding dated block has
    crossed midnight and is moved forward by whole days until it
    no longer does. Each block is corrected individually, so
    blocks with correct dates are left unchanged.

    Args:
        blocks: Blocks in chronological order.

    Returns:
        1D integer array of non-negative day offsets, one per
        block. Blocks without a date or valid timestamps get 0.
    """
    offsets = np.zeros(len(blocks), dtype=int)
    reference: datetime.date | None = None
    last: float | None = None
    for i, block in enumerate(blocks):
        date = block.observation_date
        if not isinstance(date, datetime.date) or block.timestamps is None:
            continue
        seconds = _parse_timestamps_to_seconds(block.timestamps)
        if seconds.size == 0:
            continue
        if reference is None:
            reference = date
        start = (date - reference).days * 86400.0 + float(seconds[0])
        if last is not None:
            while start - last < -43200.0:  # jump back > 12 h
                start += 86400.0
                offsets[i] += 1
        last = start
    return offsets


def _unwrap_block_times(times: np.ndarray) -> np.ndarray:
    """Unwrap chronologically ordered block times across midnight.

    A block whose time is more than 12 h earlier than the last finite
    (already corrected) block time is shifted by +86400 s, as are all
    following blocks. NaN entries are passed through and ignored for
    the comparison.

    Args:
        times: 1D array of block mean times in seconds, in observing
            order. Values may already exceed 86400.

    Returns:
        New 1D float array with cross-block midnight crossings removed.
    """
    result = np.array(times, dtype=float, copy=True)
    offset = 0.0
    last: float | None = None
    for i, t in enumerate(result):
        if not np.isfinite(t):
            continue
        corrected = float(t) + offset
        if last is not None and corrected - last < -43200.0:
            # Backward jump > 12 h: crossed midnight between blocks
            offset += 86400.0
            corrected += 86400.0
        result[i] = corrected
        last = corrected
    return result
