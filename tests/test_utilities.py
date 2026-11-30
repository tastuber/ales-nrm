"""Tests for shared utility functions."""

import datetime
import warnings
from unittest.mock import MagicMock

import numpy as np
import pytest

from ales_nrm.utilities import (
    _compute_mean_mjd,
    _get_block_mean_time_seconds,
    _get_block_times,
    _get_calibration_times,
    _mean_angle_deg,
    _parse_time_string_to_seconds,
    _parse_timestamps_to_seconds,
    _resolve_day_offsets,
    _split_valid_timestamps,
    _unwrap_block_times,
    ensure_odd,
    rotate_points_2d,
)


def _dated_block(date, timestamps):
    """Return a stand-in block with a date and timestamps."""
    block = MagicMock()
    block.observation_date = date
    block.timestamps = (
        None if timestamps is None else np.array(timestamps, dtype=object)
    )
    return block


class TestResolveDayOffsets:
    """Tests for _resolve_day_offsets."""

    D0 = datetime.date(2026, 11, 8)
    D1 = datetime.date(2026, 11, 9)

    def _offsets(self, specs):
        """Return offsets for (date, timestamps) pairs."""
        return _resolve_day_offsets([_dated_block(*s) for s in specs])

    def test_correct_dates_unchanged(self):
        """Dates already following midnight are not changed."""
        result = self._offsets(
            [(self.D0, ["23:50:00"]), (self.D1, ["00:10:00"])]
        )
        np.testing.assert_array_equal(result, [0, 0])

    def test_same_date_advanced_after_crossing(self):
        """Blocks after midnight are advanced; crossing block is not."""
        result = self._offsets(
            [
                (self.D0, ["23:40:00"]),
                (self.D0, ["23:55:00", "00:05:00"]),
                (self.D0, ["00:20:00"]),
                (self.D0, ["00:40:00"]),
            ]
        )
        np.testing.assert_array_equal(result, [0, 0, 1, 1])

    def test_mixed_dates(self):
        """Only blocks with the date before midnight are advanced."""
        result = self._offsets(
            [
                (self.D0, ["23:50:00"]),
                (self.D0, ["00:10:00"]),
                (self.D1, ["00:30:00"]),
            ]
        )
        np.testing.assert_array_equal(result, [0, 1, 0])

    def test_undated_and_invalid_skipped(self):
        """Blocks without date or valid timestamps are skipped."""
        result = self._offsets(
            [
                (self.D0, ["23:50:00"]),
                (None, ["00:00:00"]),
                (self.D0, [""]),
                (self.D0, None),
                (self.D0, ["00:30:00"]),
            ]
        )
        np.testing.assert_array_equal(result, [0, 0, 0, 0, 1])


class TestEnsureOdd:
    """Tests for the ensure_odd utility."""

    def test_odd_unchanged(self):
        """Odd input is returned unchanged."""
        assert ensure_odd(67) == 67

    def test_even_incremented(self):
        """Even input is incremented by one."""
        assert ensure_odd(64) == 65

    def test_one(self):
        """One is already odd."""
        assert ensure_odd(1) == 1

    def test_two(self):
        """Two becomes three."""
        assert ensure_odd(2) == 3

    def test_large_even(self):
        """Large even number is incremented."""
        assert ensure_odd(512) == 513

    def test_large_odd(self):
        """Large odd number is unchanged."""
        assert ensure_odd(501) == 501

    def test_zero(self):
        """Zero becomes one."""
        assert ensure_odd(0) == 1


class TestRotatePoints2D:
    """Tests for the rotate_points_2d utility."""

    def test_zero_rotation_unchanged(self):
        """Zero angle returns identical points."""
        pts = np.array([[1.0, 2.0], [3.0, 4.0]])
        center = (0.0, 0.0)
        result = rotate_points_2d(pts, center, 0.0)
        np.testing.assert_allclose(result, pts)

    def test_360_rotation_returns_original(self):
        """Full rotation returns original points."""
        pts = np.array([[1.0, 2.0], [-3.0, 5.0]])
        center = (1.0, 1.0)
        result = rotate_points_2d(pts, center, 360.0)
        np.testing.assert_allclose(result, pts, atol=1e-10)

    def test_180_rotation_reflects_through_center(self):
        """180 degrees reflects points through center."""
        center = (0.0, 0.0)
        pts = np.array([[1.0, 0.0]])
        result = rotate_points_2d(pts, center, 180.0)
        expected = np.array([[-1.0, 0.0]])
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_90_ccw(self):
        """90 degree CCW rotation."""
        center = (0.0, 0.0)
        pts = np.array([[1.0, 0.0]])
        result = rotate_points_2d(pts, center, 90.0)
        expected = np.array([[0.0, 1.0]])
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_center_invariant(self):
        """Point at center is unchanged by any rotation."""
        center = (5.0, 3.0)
        pts = np.array([[5.0, 3.0]])
        result = rotate_points_2d(pts, center, 47.0)
        np.testing.assert_allclose(result, pts, atol=1e-10)

    def test_multiple_points(self):
        """Handles arrays with multiple points."""
        center = (0.0, 0.0)
        pts = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        result = rotate_points_2d(pts, center, 90.0)
        expected = np.array([[0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        np.testing.assert_allclose(result, expected, atol=1e-10)


class TestMeanAngleDeg:
    """Tests for _mean_angle_deg."""

    @pytest.mark.parametrize(
        ("angles", "expected"),
        [
            ([170.0, -170.0], 180.0),
            ([-175.0, 165.0], 175.0),
            ([350.0, 10.0], 0.0),
        ],
        ids=["wrap_180", "wrap_off_center", "wrap_0"],
    )
    def test_wrap(self, angles, expected):
        """Angles across +/-180 deg or 0/360 deg are averaged."""
        result = _mean_angle_deg(np.array(angles))
        assert result == pytest.approx(expected, abs=1e-12)

    def test_equals_arithmetic_mean_without_wrap(self):
        """Without a wrap the result equals np.mean."""
        angles = np.array([-35.0, -35.0, -20.0, 5.0])
        result = _mean_angle_deg(angles)
        assert result == pytest.approx(np.mean(angles), abs=1e-12)

    def test_nan_propagates(self):
        """NaN propagates as with np.mean."""
        assert np.isnan(_mean_angle_deg(np.array([10.0, np.nan])))


class TestParseTimeStringToSeconds:
    """Tests for _parse_time_string_to_seconds helper."""

    def test_midnight(self):
        """Midnight parses to 0 seconds."""
        assert _parse_time_string_to_seconds("00:00:00.000") == 0.0

    def test_noon(self):
        """Noon parses to 43200 seconds."""
        assert _parse_time_string_to_seconds("12:00:00.000") == 43200.0

    def test_fractional_seconds(self):
        """Fractional seconds are preserved."""
        result = _parse_time_string_to_seconds("01:02:03.456")
        expected = 3600 + 120 + 3.456
        assert result == pytest.approx(expected)

    def test_without_fractional(self):
        """Works without fractional seconds."""
        result = _parse_time_string_to_seconds("08:30:00")
        assert result == pytest.approx(8 * 3600 + 30 * 60)

    def test_leading_whitespace(self):
        """Leading/trailing whitespace is handled."""
        result = _parse_time_string_to_seconds("  12:00:00.000  ")
        assert result == pytest.approx(43200.0)

    def test_hours_minutes_only(self):
        """HH:MM without seconds is accepted."""
        result = _parse_time_string_to_seconds("08:30")
        assert result == pytest.approx(8 * 3600 + 30 * 60)

    @pytest.mark.parametrize("time_str", ["", "12", "BADTIME", "08:xx"])
    def test_invalid_raises_value_error(self, time_str):
        """Unparsable strings raise ValueError."""
        with pytest.raises(ValueError):
            _parse_time_string_to_seconds(time_str)


class TestSplitValidTimestamps:
    """Tests for _split_valid_timestamps."""

    def test_valid_entries_kept_in_order(self):
        """Valid entries and their seconds are returned in order."""
        stamps = np.array(["08:00:00.000", "08:30"], dtype=object)
        valid, seconds = _split_valid_timestamps(stamps)
        assert valid == ["08:00:00.000", "08:30"]
        np.testing.assert_allclose(seconds, [28800.0, 30600.0])

    def test_empty_skipped_silently(self):
        """Empty placeholders are skipped without a warning."""
        stamps = np.array(["", "08:00:00.000", "  "], dtype=object)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            valid, seconds = _split_valid_timestamps(stamps)
        assert valid == ["08:00:00.000"]
        np.testing.assert_allclose(seconds, [28800.0])

    def test_malformed_skipped_with_warning(self):
        """Malformed entries are skipped with a warning."""
        stamps = np.array(["BADTIME", "08:00:00.000"], dtype=object)
        with pytest.warns(UserWarning, match="Skipping invalid.*BADTIME"):
            valid, _ = _split_valid_timestamps(stamps)
        assert valid == ["08:00:00.000"]


class TestParseTimestampsToSeconds:
    """Tests for _parse_timestamps_to_seconds helper."""

    def test_simple_sequence(self):
        """Normal sequence without midnight crossing."""
        stamps = np.array(["08:00:00.000", "08:15:00.000", "08:30:00.000"])
        result = _parse_timestamps_to_seconds(stamps)
        expected = np.array([28800.0, 29700.0, 30600.0])
        np.testing.assert_allclose(result, expected)

    def test_midnight_crossing(self):
        """Timestamps spanning midnight get unwrapped."""
        stamps = np.array(["23:50:00.000", "23:55:00.000", "00:05:00.000"])
        result = _parse_timestamps_to_seconds(stamps)
        # Last timestamp should be unwrapped to > 86400
        assert result[2] > 86400.0
        # Should be monotonically increasing
        assert result[1] > result[0]
        assert result[2] > result[1]

    def test_midnight_crossing_value(self):
        """Midnight-crossing unwrap gives correct value."""
        stamps = np.array(["23:59:00.000", "00:01:00.000"])
        result = _parse_timestamps_to_seconds(stamps)
        expected_second = 86400.0 + 60.0  # 00:01 = 86460 seconds
        assert result[1] == pytest.approx(expected_second)

    def test_no_crossing_near_midnight(self):
        """Sequence near midnight but not crossing is unmodified."""
        stamps = np.array(["23:50:00.000", "23:55:00.000", "23:59:00.000"])
        result = _parse_timestamps_to_seconds(stamps)
        # All should be < 86400
        assert np.all(result < 86400.0)

    def test_single_timestamp(self):
        """Single timestamp works."""
        stamps = np.array(["12:00:00.000"])
        result = _parse_timestamps_to_seconds(stamps)
        assert result[0] == pytest.approx(43200.0)

    def test_invalid_skipped_before_unwrap(self):
        """Invalid entries are skipped; crossing is still detected."""
        stamps = np.array(["23:59:00.000", "", "00:01:00.000"], dtype=object)
        result = _parse_timestamps_to_seconds(stamps)
        np.testing.assert_allclose(result, [86340.0, 86460.0])

    def test_all_invalid_gives_empty(self):
        """No valid entry yields an empty float array."""
        stamps = np.array(["", ""], dtype=object)
        result = _parse_timestamps_to_seconds(stamps)
        assert result.shape == (0,)
        assert result.dtype == np.float64


class TestComputeMeanMjd:
    """Tests for _compute_mean_mjd helper."""

    def test_none_date_returns_none(self):
        """Returns None when observation_date is None."""
        stamps = np.array(["08:00:00.000", "09:00:00.000"])
        assert _compute_mean_mjd(None, stamps) is None

    def test_known_date(self):
        """Computes reasonable MJD for known date and time."""
        date = datetime.date(2023, 1, 1)
        stamps = np.array(["12:00:00.000"])
        mjd = _compute_mean_mjd(date, stamps)
        # 2023-01-01 12:00 UT should be MJD ~59945.5
        assert mjd is not None
        assert mjd == pytest.approx(59945.5, abs=0.01)

    def test_mean_of_timestamps(self):
        """MJD reflects mean of multiple timestamps."""
        date = datetime.date(2023, 1, 1)
        stamps_early = np.array(["06:00:00.000"])
        stamps_late = np.array(["18:00:00.000"])
        stamps_both = np.array(["06:00:00.000", "18:00:00.000"])

        mjd_early = _compute_mean_mjd(date, stamps_early)
        mjd_late = _compute_mean_mjd(date, stamps_late)
        mjd_both = _compute_mean_mjd(date, stamps_both)

        # Mean should be between early and late
        assert mjd_early < mjd_both < mjd_late

    def test_midnight_crossing_mjd(self):
        """MJD handles midnight crossing correctly."""
        date = datetime.date(2023, 1, 1)
        stamps = np.array(["23:59:00.000", "00:01:00.000"])
        mjd = _compute_mean_mjd(date, stamps)
        # Mean is midnight = start of Jan 2
        # observation_date is Jan 1 (date before midnight)
        assert mjd is not None
        # Should be very close to MJD of 2023-01-02 00:00
        assert mjd == pytest.approx(59946.0, abs=0.01)

    def test_type_is_float(self):
        """Return type is float."""
        date = datetime.date(2023, 6, 15)
        stamps = np.array(["12:00:00.000"])
        mjd = _compute_mean_mjd(date, stamps)
        assert isinstance(mjd, float)

    def test_empty_entries_skipped(self):
        """Empty timestamps do not affect the mean."""
        date = datetime.date(2023, 1, 1)
        stamps = np.array(["", "12:00:00.000", ""], dtype=object)
        mjd = _compute_mean_mjd(date, stamps)
        assert mjd == pytest.approx(59945.5, abs=0.01)

    def test_no_valid_timestamps_raises(self):
        """A date without valid timestamps raises ValueError."""
        date = datetime.date(2023, 1, 1)
        stamps = np.array(["", ""], dtype=object)
        with pytest.raises(ValueError, match="no valid timestamps"):
            _compute_mean_mjd(date, stamps)

    def test_no_date_does_not_parse(self):
        """Without a date, timestamps are not inspected."""
        stamps = np.array(["BADTIME"], dtype=object)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _compute_mean_mjd(None, stamps) is None


class TestGetBlockMeanTimeSeconds:
    """Tests for _get_block_mean_time_seconds."""

    def test_simple_timestamps(self):
        """Computes correct mean for simple timestamps."""
        block = MagicMock()
        block.timestamps = np.array(
            ["08:00:00.000", "08:10:00.000"],
            dtype=object,
        )
        result = _get_block_mean_time_seconds(block)
        expected = 8 * 3600 + 5 * 60
        assert result == pytest.approx(expected)

    def test_midnight_crossing(self):
        """Handles midnight crossing correctly."""
        block = MagicMock()
        block.timestamps = np.array(
            ["23:55:00.000", "00:05:00.000"],
            dtype=object,
        )
        result = _get_block_mean_time_seconds(block)
        assert result == pytest.approx(86400.0)

    def test_empty_timestamps_raises(self):
        """Raises ValueError if no valid timestamps."""
        block = MagicMock()
        block.target = "test"
        block.timestamps = np.array([], dtype=object)
        with pytest.raises(ValueError, match="no valid timestamps"):
            _get_block_mean_time_seconds(block)

    def test_empty_entries_skipped(self):
        """Empty timestamps are excluded from the mean."""
        block = MagicMock()
        block.timestamps = np.array(
            ["", "08:00:00.000", "08:10:00.000"], dtype=object
        )
        result = _get_block_mean_time_seconds(block)
        assert result == pytest.approx(8 * 3600 + 5 * 60)

    def test_all_empty_raises(self):
        """Only empty timestamps raise ValueError."""
        block = MagicMock()
        block.target = "test"
        block.timestamps = np.array(["", ""], dtype=object)
        with pytest.raises(ValueError, match="no valid timestamps"):
            _get_block_mean_time_seconds(block)


class TestGetBlockTimes:
    """Tests for _get_block_times."""

    def test_multiple_blocks(self):
        """Returns correct times for multiple blocks."""
        block1 = MagicMock()
        block1.timestamps = np.array(
            ["07:50:00.000", "07:55:00.000"],
            dtype=object,
        )
        block2 = MagicMock()
        block2.timestamps = np.array(
            ["08:00:00.000", "08:10:00.000", "08:20:00.000"],
            dtype=object,
        )
        times = _get_block_times([block1, block2])
        assert times.shape == (2,)
        expected_1 = 7 * 3600 + 52 * 60 + 30
        expected_2 = 8 * 3600 + 10 * 60
        assert times[0] == pytest.approx(expected_1)
        assert times[1] == pytest.approx(expected_2)

    def test_single_block(self):
        """Returns correct time for a single block."""
        block = MagicMock()
        block.timestamps = np.array(
            ["12:00:00.000"],
            dtype=object,
        )
        times = _get_block_times([block])
        assert times.shape == (1,)
        assert times[0] == pytest.approx(43200.0)


class TestUnwrapBlockTimes:
    """Tests for _unwrap_block_times."""

    def test_no_crossing_unchanged(self):
        """Monotonic times without crossing are returned unchanged."""
        times = np.array([28800.0, 30000.0, 32000.0])
        result = _unwrap_block_times(times)
        np.testing.assert_allclose(result, times)

    def test_small_backward_jump_not_shifted(self):
        """Backward jumps shorter than 12 h are not unwrapped."""
        times = np.array([30000.0, 29000.0])
        result = _unwrap_block_times(times)
        np.testing.assert_allclose(result, times)

    def test_crossing_between_blocks(self):
        """Blocks after a cross-block midnight are shifted."""
        times = np.array([85800.0, 86100.0, 300.0, 900.0])
        result = _unwrap_block_times(times)
        expected = np.array([85800.0, 86100.0, 86700.0, 87300.0])
        np.testing.assert_allclose(result, expected)

    def test_input_above_day_then_post_midnight(self):
        """Within-block unwrapped time followed by post-midnight."""
        times = np.array([86000.0, 86460.0, 600.0])
        result = _unwrap_block_times(times)
        expected = np.array([86000.0, 86460.0, 87000.0])
        np.testing.assert_allclose(result, expected)

    def test_nan_in_middle(self):
        """NaN in the middle is passed through and ignored."""
        times = np.array([86000.0, np.nan, 300.0])
        result = _unwrap_block_times(times)
        expected = np.array([86000.0, np.nan, 86700.0])
        np.testing.assert_allclose(result, expected)

    def test_nan_at_start(self):
        """Leading NaN is passed through and ignored."""
        times = np.array([np.nan, 86000.0, 300.0])
        result = _unwrap_block_times(times)
        expected = np.array([np.nan, 86000.0, 86700.0])
        np.testing.assert_allclose(result, expected)

    def test_empty(self):
        """Empty input yields an empty float array."""
        result = _unwrap_block_times(np.array([]))
        assert result.shape == (0,)
        assert result.dtype == np.float64

    def test_input_not_modified(self):
        """Input array is not modified; a new array is returned."""
        times = np.array([86000.0, 300.0])
        original = times.copy()
        result = _unwrap_block_times(times)
        np.testing.assert_array_equal(times, original)
        assert result is not times


class TestGetCalibrationTimes:
    """Tests for _get_calibration_times."""

    D0 = datetime.date(2026, 11, 8)
    D1 = datetime.date(2026, 11, 9)

    def _times(self, sci, cals):
        """Return calibration times for (date, timestamps) specs."""
        return _get_calibration_times(
            _dated_block(*sci), [_dated_block(*c) for c in cals]
        )

    def test_no_crossing(self):
        """Times without a crossing are unchanged."""
        sci_t, cal_t = self._times(
            (None, ["08:10:00"]),
            [(None, ["08:00:00"]), (None, ["08:20:00"])],
        )
        assert sci_t == pytest.approx(29400.0)
        np.testing.assert_allclose(cal_t, [28800.0, 30000.0])

    def test_crossing_unordered_calibrators(self):
        """A crossing is unwrapped for calibrators in any order."""
        sci_t, cal_t = self._times(
            (None, ["00:10:00"]),
            [(None, ["00:30:00"]), (None, ["23:50:00"])],
        )
        assert sci_t == pytest.approx(87000.0)
        np.testing.assert_allclose(cal_t, [88200.0, 85800.0])

    def test_block_mean_above_one_day(self):
        """A block crossing midnight itself is placed correctly."""
        sci_t, cal_t = self._times(
            (None, ["23:55:00", "00:05:00"]),
            [(None, ["23:50:00"]), (None, ["00:20:00"])],
        )
        assert sci_t == pytest.approx(86400.0)
        np.testing.assert_allclose(cal_t, [85800.0, 87600.0])

    def test_dates_used_when_all_dated(self):
        """Dated blocks are offset by their dates."""
        sci_t, cal_t = self._times(
            (self.D1, ["00:10:00"]),
            [(self.D1, ["00:30:00"]), (self.D0, ["23:50:00"])],
        )
        assert sci_t == pytest.approx(87000.0)
        np.testing.assert_allclose(cal_t, [88200.0, 85800.0])

    def test_dated_span_above_12h_warns(self):
        """Dated blocks spanning more than 12 h raise a warning."""
        with pytest.warns(UserWarning, match="observation_date"):
            sci_t, cal_t = self._times(
                (self.D0, ["00:10:00"]),
                [(self.D0, ["23:50:00"]), (self.D0, ["00:30:00"])],
            )
        assert sci_t == pytest.approx(600.0)
        np.testing.assert_allclose(cal_t, [85800.0, 1800.0])

    def test_mixed_dates_use_circular_unwrap(self):
        """Partly dated blocks fall back to circular unwrapping."""
        sci_t, cal_t = self._times(
            (self.D1, ["00:10:00"]),
            [(None, ["23:50:00"]), (None, ["00:30:00"])],
        )
        assert sci_t == pytest.approx(87000.0)
        np.testing.assert_allclose(cal_t, [85800.0, 88200.0])

    def test_ambiguous_span_raises(self):
        """Undated blocks spanning 12 h or more raise ValueError."""
        with pytest.raises(ValueError, match="observation_date"):
            self._times(
                (None, ["08:00:00"]),
                [(None, ["00:00:00"]), (None, ["16:00:00"])],
            )
