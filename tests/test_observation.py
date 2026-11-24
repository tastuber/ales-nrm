"""Tests for observing block and observation sequence management."""

import datetime
import logging
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from astropy.io import fits

from ales_nrm.observables import Observables
from ales_nrm.observation import (
    BlockType,
    ObservingBlock,
    ObservingSequence,
)
from tests.conftest import write_test_cube


@pytest.fixture()
def sample_directory(tmp_path, sample_cube, sample_wavelengths):
    """Create a directory with synthetic FITS cubes."""
    para_angles = [10.0, 20.0, 30.0, 40.0, 50.0]
    altitudes = [55.0, 60.0, 65.0, 70.0, 75.0]
    times = [
        "08:00:00.000",
        "08:01:00.000",
        "08:02:00.000",
        "08:03:00.000",
        "08:04:00.000",
    ]
    for i, num in enumerate(range(5001, 5006)):
        filepath = tmp_path / f"cube_lm_251108_{num:06d}.fits"
        write_test_cube(
            filepath,
            sample_cube,
            sample_wavelengths,
            extra_header={
                "LBT_PARA": para_angles[i],
                "LBT_ALT": altitudes[i],
                "TIME-OBS": times[i],
            },
        )
    return tmp_path


@pytest.fixture()
def sci_block(sample_directory):
    """Create a science block for testing."""
    return ObservingBlock(
        block_type=BlockType.SCI,
        target="test target",
        directory=sample_directory,
        file_range=(5001, 5003),
    )


@pytest.fixture()
def cal_block(sample_directory):
    """Create a calibrator block for testing."""
    return ObservingBlock(
        block_type=BlockType.CAL,
        target="test calibrator",
        directory=sample_directory,
        file_range=(5004, 5005),
    )


def _write_timed_cubes(directory, cube, wavelengths, times, first=7001):
    """Write one cube per TIME-OBS value, numbered from ``first``."""
    for k, time_obs in enumerate(times):
        write_test_cube(
            directory / f"cube_lm_251108_{first + k:06d}.fits",
            cube,
            wavelengths,
            extra_header={"TIME-OBS": time_obs},
        )


def _loaded_block(directory, date, timestamps):
    """Return a block marked as loaded with given timestamps."""
    block = ObservingBlock("SCI", "test", directory, observation_date=date)
    block.cubes = np.zeros((1, 1, 1, 1))
    block.timestamps = np.array(timestamps, dtype=object)
    return block


class TestResolveObservationDates:
    """Tests for ObservingSequence.resolve_observation_dates."""

    D0 = datetime.date(2026, 11, 8)
    D1 = datetime.date(2026, 11, 9)

    def test_construction_resolves_loaded_blocks(self, tmp_path):
        """Creating a sequence advances post-midnight dates."""
        b0 = _loaded_block(tmp_path, self.D0, ["23:50:00.000"])
        b1 = _loaded_block(tmp_path, self.D0, ["00:10:00.000"])
        ObservingSequence(blocks=[b0, b1])
        assert b0.observation_date == self.D0
        assert b1.observation_date == self.D1

    def test_correct_dates_unchanged_and_idempotent(self, tmp_path):
        """Correct dates stay; repeated calls change nothing."""
        b0 = _loaded_block(tmp_path, self.D0, ["23:50:00.000"])
        b1 = _loaded_block(tmp_path, self.D1, ["00:10:00.000"])
        seq = ObservingSequence(blocks=[b0, b1])
        seq.resolve_observation_dates()
        assert [b.observation_date for b in seq] == [self.D0, self.D1]

    def test_set_observation_date_resolves(self, tmp_path):
        """A shared date is resolved for loaded blocks."""
        b0 = _loaded_block(tmp_path, None, ["23:50:00.000"])
        b1 = _loaded_block(tmp_path, None, ["00:10:00.000"])
        seq = ObservingSequence(blocks=[b0, b1])
        seq.set_observation_date("2026-11-08")
        assert [b.observation_date for b in seq] == [self.D0, self.D1]

    def test_load_all_resolves(
        self, tmp_path, sample_cube, sample_wavelengths
    ):
        """Dates set before loading are resolved by load_all()."""
        _write_timed_cubes(
            tmp_path,
            sample_cube,
            sample_wavelengths,
            ["23:50:00.000", "00:10:00.000"],
        )
        blocks = [
            ObservingBlock(
                "SCI",
                "test",
                tmp_path,
                file_range=(num, num),
                observation_date=self.D0,
            )
            for num in (7001, 7002)
        ]
        seq = ObservingSequence(blocks=blocks)
        seq.load_all()
        assert [b.observation_date for b in seq] == [self.D0, self.D1]

    def test_change_is_logged(self, tmp_path, caplog):
        """Each advanced date is logged at INFO level."""
        b0 = _loaded_block(tmp_path, self.D0, ["23:50:00.000"])
        b1 = _loaded_block(tmp_path, self.D0, ["00:10:00.000"])
        with caplog.at_level(logging.INFO, logger="ales_nrm.observation"):
            ObservingSequence(blocks=[b0, b1])
        assert (
            "Advanced observation_date of SCI block 'test' from "
            "2026-11-08 to 2026-11-09" in caplog.text
        )


class TestBlockType:
    """Tests for the BlockType enum."""

    def test_sci_value(self):
        """Verify SCI enum value."""
        assert BlockType.SCI.value == "SCI"

    def test_cal_value(self):
        """Verify CAL enum value."""
        assert BlockType.CAL.value == "CAL"

    def test_construct_from_string(self):
        """Construct BlockType from its string value."""
        assert BlockType("SCI") == BlockType.SCI
        assert BlockType("CAL") == BlockType.CAL

    def test_invalid_string(self):
        """Raise ValueError for invalid block type string."""
        with pytest.raises(ValueError):
            BlockType("INVALID")

    def test_members_are_strings(self):
        """Members are str and compare equal to their values."""
        assert isinstance(BlockType.CAL, str)
        assert BlockType.CAL == "CAL"
        assert str(BlockType.CAL) == "CAL"
        assert f"{BlockType.SCI}" == "SCI"


class TestObservingBlock:
    """Tests for the ObservingBlock dataclass."""

    def test_creation(self, sci_block):
        """Create a block with correct attributes."""
        assert sci_block.block_type == BlockType.SCI
        assert sci_block.target == "test target"
        assert sci_block.file_range == (5001, 5003)

    def test_creation_without_file_range(self, sample_directory):
        """Create a block without specifying file_range."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
        )
        assert block.file_range is None

    def test_block_type_from_string(self, sample_directory):
        """Accept a string and convert to BlockType enum."""
        block = ObservingBlock(
            block_type="SCI",
            target="test target",
            directory=sample_directory,
            file_range=(5001, 5003),
        )
        assert block.block_type == BlockType.SCI

    def test_invalid_file_range(self, sample_directory):
        """Raise ValueError if file_range start > end."""
        with pytest.raises(
            ValueError,
            match="file_range start",
        ):
            ObservingBlock(
                block_type=BlockType.SCI,
                target="test target",
                directory=sample_directory,
                file_range=(5005, 5001),
            )

    def test_not_loaded_initially(self, sci_block):
        """Block is not loaded before calling load()."""
        assert not sci_block.is_loaded
        assert sci_block.n_files is None
        assert sci_block.cubes is None

    def test_load_with_file_range(self, sci_block, sample_wavelengths):
        """Load data from FITS files into the block."""
        sci_block.load()

        assert sci_block.is_loaded
        assert sci_block.n_files == 3
        assert sci_block.cubes.ndim == 4
        assert sci_block.cubes.shape[0] == 3
        np.testing.assert_allclose(
            sci_block.wavelengths,
            sample_wavelengths,
        )
        assert len(sci_block.headers) == 3
        np.testing.assert_array_equal(
            sci_block.file_numbers,
            [5001, 5002, 5003],
        )

    def test_load_without_file_range(
        self, sample_directory, sample_wavelengths
    ):
        """Load all files when file_range is None."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
        )
        block.load()

        assert block.is_loaded
        assert block.n_files == 5
        np.testing.assert_array_equal(
            block.file_numbers,
            [5001, 5002, 5003, 5004, 5005],
        )

    def test_directory_converted_to_path(
        self,
        sample_directory,
    ):
        """Convert string directory to Path object."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=str(sample_directory),
            file_range=(5001, 5003),
        )
        assert isinstance(
            block.directory,
            type(sample_directory),
        )


class TestCalibrateObservables:
    """Tests for ObservingBlock.calibrate_observables."""

    def test_not_loaded_raises(self, sample_directory):
        """Raises RuntimeError if block not loaded."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test",
            directory=sample_directory,
            file_range=(5001, 5003),
        )

        with pytest.raises(RuntimeError, match="not been loaded"):
            block.calibrate_observables(calibrator_blocks=[MagicMock()])

    def test_unknown_backend_raises(self, sci_block):
        """Raises ValueError for unrecognized backend."""
        sci_block.load()
        with pytest.raises(ValueError, match="Unknown calibration backend"):
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                backend="nonexistent",
            )

    def test_unknown_backend_mentions_both(self, sci_block):
        """Error message mentions both 'sampy' and 'native'."""
        sci_block.load()
        with pytest.raises(ValueError, match="'sampy', 'native'"):
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                backend="nonexistent",
            )

    def test_normalizes_single_calibrator(self, sci_block, sample_directory):
        """Single calibrator (not list) is normalized to list."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.sampy_interface.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ) as mock_cb:
            sci_block.calibrate_observables(
                calibrator_blocks=MagicMock(),
                calibrate={"t3phi", "vis2"},
            )

        # calibrate_block received a list
        call_args = mock_cb.call_args
        cal_arg = call_args[0][1]
        assert isinstance(cal_arg, list)
        assert len(cal_arg) == 1

    def test_stores_under_output_label(self, sci_block, sample_directory):
        """Result stored under output_label in observables."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.sampy_interface.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ):
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                output_label="my_cal",
                calibrate={"t3phi", "vis2"},
            )

        assert "my_cal" in sci_block.observables
        assert sci_block.observables["my_cal"] is mock_cal_obs

    def test_backend_kwargs_forwarded(self, sci_block):
        """Backend kwargs are forwarded to calibrate_block."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.sampy_interface.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ) as mock_cb:
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                calibrate={"t3phi", "vis2"},
                poly_order=2,
                display=True,
            )

        call_kwargs = mock_cb.call_args[1]
        assert call_kwargs["poly_order"] == 2
        assert call_kwargs["display"] is True

    def test_calibrate_flags_forwarded(self, sci_block):
        """calibrate={'vis2'} translates to correct SAMpy flags."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.sampy_interface.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ) as mock_cb:
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                calibrate={"vis2"},
            )

        call_kwargs = mock_cb.call_args[1]
        assert call_kwargs["calibrate_cp"] is False
        assert call_kwargs["calibrate_vis2"] is True

    def test_default_backend_is_sampy(self, sci_block):
        """Default backend dispatches to sampy."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.sampy_interface.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ) as mock_cb:
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                calibrate={"t3phi", "vis2"},
            )

        mock_cb.assert_called_once()

    def test_calibrate_none_means_all(self, sci_block):
        """calibrate=None passes cp=True, vis2=True to SAMpy."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.sampy_interface.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ) as mock_cb:
            with pytest.warns(UserWarning, match="does not support"):
                sci_block.calibrate_observables(
                    calibrator_blocks=[MagicMock()],
                    calibrate=None,
                )

        call_kwargs = mock_cb.call_args[1]
        assert call_kwargs["calibrate_cp"] is True
        assert call_kwargs["calibrate_vis2"] is True

    def test_calibrate_invalid_key_raises(self, sci_block):
        """calibrate={'invalid'} raises ValueError."""
        sci_block.load()
        with pytest.raises(ValueError, match="Invalid observable"):
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                calibrate={"invalid"},
            )

    def test_calibrate_empty_set_raises(self, sci_block):
        """calibrate=set() raises ValueError."""
        sci_block.load()
        with pytest.raises(ValueError, match="must not be empty"):
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                calibrate=set(),
            )

    def test_sampy_unsupported_warns(self, sci_block):
        """calibrate={'visphi'} with sampy issues UserWarning."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.sampy_interface.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ):
            with pytest.warns(UserWarning, match="does not support"):
                sci_block.calibrate_observables(
                    calibrator_blocks=[MagicMock()],
                    calibrate={"visphi"},
                )

    def test_sampy_translate_calibrate_set(self, sci_block):
        """calibrate={'t3phi', 'vis2'} -> cp=True, vis2=True."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.sampy_interface.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ) as mock_cb:
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                calibrate={"t3phi", "vis2"},
            )

        call_kwargs = mock_cb.call_args[1]
        assert call_kwargs["calibrate_cp"] is True
        assert call_kwargs["calibrate_vis2"] is True

    def test_sampy_translate_vis2_only(self, sci_block):
        """calibrate={'vis2'} -> cp=False, vis2=True."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.sampy_interface.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ) as mock_cb:
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                calibrate={"vis2"},
            )

        call_kwargs = mock_cb.call_args[1]
        assert call_kwargs["calibrate_cp"] is False
        assert call_kwargs["calibrate_vis2"] is True

    def test_native_backend_dispatches(self, sci_block):
        """backend='native' dispatches to calibrate module."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ) as mock_cb:
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                backend="native",
            )

        mock_cb.assert_called_once()

    def test_native_method_kwarg_forwarded(self, sci_block):
        """method='linear' forwarded via backend_kwargs."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ) as mock_cb:
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                backend="native",
                method="linear",
            )

        call_kwargs = mock_cb.call_args[1]
        assert call_kwargs["method"] == "linear"

    def test_scatter_blocks_non_native_raises(self, sci_block):
        """scatter_blocks with non-native backend raises."""
        sci_block.load()
        with pytest.raises(ValueError, match="only supported with.*native"):
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                backend="sampy",
                scatter_blocks=[MagicMock(), MagicMock()],
                calibrate={"t3phi", "vis2"},
            )

    def test_scatter_blocks_none_unchanged(self, sci_block):
        """scatter_blocks=None preserves propagated errors."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        with patch(
            "ales_nrm.calibrate.calibrate_block",
            return_value=mock_cal_obs,
        ):
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                backend="native",
                scatter_blocks=None,
            )

        # compute_scatter_uncertainties not called
        assert sci_block.observables["calibrated"] is mock_cal_obs

    def test_scatter_blocks_calls_compute(self, sci_block):
        """scatter_blocks triggers compute_scatter_uncertainties."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        scatter = [MagicMock(), MagicMock()]

        with (
            patch(
                "ales_nrm.calibrate.calibrate_block",
                return_value=mock_cal_obs,
            ),
            patch(
                "ales_nrm.calibrate.compute_scatter_uncertainties",
            ) as mock_scatter,
        ):
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                backend="native",
                scatter_blocks=scatter,
                scatter_label="my_label",
                calibrate={"t3phi"},
            )

        mock_scatter.assert_called_once_with(
            mock_cal_obs,
            scatter,
            scatter_label="my_label",
            calibrate={"t3phi"},
        )

    def test_scatter_blocks_custom_label_forwarded(self, sci_block):
        """scatter_label is forwarded to compute function."""
        sci_block.load()

        mock_cal_obs = MagicMock()
        scatter = [MagicMock(), MagicMock()]

        with (
            patch(
                "ales_nrm.calibrate.calibrate_block",
                return_value=mock_cal_obs,
            ),
            patch(
                "ales_nrm.calibrate.compute_scatter_uncertainties",
            ) as mock_scatter,
        ):
            sci_block.calibrate_observables(
                calibrator_blocks=[MagicMock()],
                backend="native",
                scatter_blocks=scatter,
                scatter_label="special",
            )

        call_kwargs = mock_scatter.call_args[1]
        assert call_kwargs["scatter_label"] == "special"


class TestObservingBlockValidation:
    """Tests for file validation after loading."""

    def test_no_warning_when_all_files_present(self, sci_block):
        """No warning when loaded files match file_range."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sci_block.load()

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_warning_on_missing_files(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Warn when fewer files found than expected."""
        for num in [5001, 5003]:
            filepath = tmp_path / f"cube_lm_251108_{num:06d}.fits"
            write_test_cube(
                filepath,
                sample_cube,
                sample_wavelengths,
            )

        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=tmp_path,
            file_range=(5001, 5003),
        )

        with pytest.warns(UserWarning, match="expected 3"):
            block.load()

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_warning_lists_missing_numbers(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Warn with specific missing file numbers."""
        for num in [5001, 5003]:
            filepath = tmp_path / f"cube_lm_251108_{num:06d}.fits"
            write_test_cube(
                filepath,
                sample_cube,
                sample_wavelengths,
            )

        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=tmp_path,
            file_range=(5001, 5003),
        )

        with pytest.warns(UserWarning, match="missing file numbers"):
            block.load()

    def test_no_validation_without_file_range(self, sample_directory):
        """No validation warnings when file_range is None."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            block.load()


class TestObservingBlockSummary:
    """Tests for ObservingBlock.summary()."""

    def test_summary_unloaded_with_file_range(self, sci_block):
        """Summary shows expected count when not loaded."""
        summary = sci_block.summary()
        assert "SCI" in summary
        assert "test target" in summary
        assert "3 files expected" in summary
        assert "not loaded" in summary

    def test_summary_loaded_with_file_range(self, sci_block):
        """Summary shows loaded/expected count after loading."""
        sci_block.load()
        summary = sci_block.summary()
        assert "SCI" in summary
        assert "test target" in summary
        assert "3/3 files loaded/expected" in summary

    def test_summary_unloaded_without_file_range(
        self,
        sample_directory,
    ):
        """Summary shows unknown count when no range set."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
        )
        summary = block.summary()
        assert "file count unknown" in summary
        assert "not loaded" in summary

    def test_summary_loaded_without_file_range(
        self,
        sample_directory,
    ):
        """Summary shows actual count when loaded without range."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
        )
        block.load()
        summary = block.summary()
        assert "5 files loaded" in summary

    def test_summary_cal_block(self, cal_block):
        """Summary shows CAL type for calibrator blocks."""
        summary = cal_block.summary()
        assert "CAL" in summary
        assert "test calibrator" in summary

    def test_summary_stacked(self, sample_directory):
        """Summary shows stacking state and group sizes."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
            file_range=(5001, 5005),
        )
        block.load()
        block.stack_frames(group_size=5)
        summary = block.summary()
        assert "stacked" in summary
        assert "1 cubes from groups of 5" in summary
        assert "method='median'" in summary

    def test_summary_no_observables_no_extra_output(self, sci_block):
        """Summary unchanged when no observables extracted."""
        sci_block.load()
        summary = sci_block.summary()
        assert "observables" not in summary

    def test_summary_shows_observables_labels(self, sci_block):
        """Summary shows observables labels when present."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        sci_block.load()

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            sci_block.extract_observables(mask=mask, label="raw", mask_dirs={})

        summary = sci_block.summary()
        assert "observables" in summary
        assert "raw" in summary

    def test_summary_shows_multiple_labels(self, sci_block):
        """Summary shows all observables labels."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        sci_block.load()

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            sci_block.extract_observables(mask=mask, label="raw", mask_dirs={})
            sci_block.extract_observables(
                mask=mask, label="calibrated", mask_dirs={}
            )

        summary = sci_block.summary()
        assert "raw" in summary
        assert "calibrated" in summary

    def test_summary_unloaded_no_observables_info(self, sci_block):
        """Unloaded block summary has no observables info."""
        summary = sci_block.summary()
        assert "observables" not in summary


class TestStackFrames:
    """Tests for ObservingBlock.stack_frames()."""

    def test_stack_not_loaded(self, sci_block):
        """Raise RuntimeError if stacking before loading."""
        with pytest.raises(RuntimeError, match="not been loaded"):
            sci_block.stack_frames(group_size=3)

    def test_stack_already_stacked(self, sci_block):
        """Raise RuntimeError if stacking already-stacked data."""
        sci_block.load()
        sci_block.stack_frames(group_size=3)
        with pytest.raises(RuntimeError, match="already been stacked"):
            sci_block.stack_frames(group_size=1)

    def test_stack_no_args(self, sci_block):
        """Raise ValueError if neither group_size nor groups."""
        sci_block.load()
        with pytest.raises(ValueError, match="Specify exactly one"):
            sci_block.stack_frames()

    def test_stack_both_args(self, sci_block):
        """Raise ValueError if both group_size and groups."""
        sci_block.load()
        with pytest.raises(ValueError, match="Specify exactly one"):
            sci_block.stack_frames(
                group_size=2,
                groups=[[5001, 5002]],
            )

    def test_stack_invalid_method(self, sci_block):
        """Raise ValueError for invalid stacking method."""
        sci_block.load()
        with pytest.raises(ValueError, match="Unknown stacking method"):
            sci_block.stack_frames(group_size=3, method="sum")

    def test_stack_invalid_remainder(self, sci_block):
        """Raise ValueError for invalid remainder option."""
        sci_block.load()
        with pytest.raises(ValueError, match="remainder must be"):
            sci_block.stack_frames(group_size=2, remainder="invalid")

    @pytest.mark.filterwarnings(
        "ignore::astropy.utils.exceptions.AstropyUserWarning"
    )
    def test_stack_with_centering(self, sci_block):
        """Stack with centering enabled completes."""
        sci_block.load()
        sci_block.stack_frames(
            group_size=3,
            center=True,
        )
        assert sci_block.is_stacked
        assert sci_block.n_files == 1

    def test_stack_invalid_group_size(self, sci_block):
        """Raise ValueError for group_size < 1."""
        sci_block.load()
        with pytest.raises(ValueError, match="group_size must be"):
            sci_block.stack_frames(group_size=0)

    def test_stack_group_size_all(self, sci_block):
        """Stack all frames into a single cube."""
        sci_block.load()
        original_shape = sci_block.cubes.shape[1:]
        sci_block.stack_frames(group_size=3)

        assert sci_block.is_stacked
        assert sci_block.n_files == 1
        assert sci_block.cubes.shape == (1, *original_shape)
        assert sci_block.file_numbers[0] == 5001
        assert len(sci_block.headers) == 1
        assert len(sci_block.stacking_groups) == 1
        np.testing.assert_array_equal(
            sci_block.stacking_groups[0],
            [5001, 5002, 5003],
        )

    def test_stack_group_size_one(self, sample_directory):
        """Stack with group_size=1 preserves all frames."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5005),
        )
        block.load()
        original_cubes = block.cubes.copy()
        block.stack_frames(group_size=1)

        assert block.is_stacked
        assert block.n_files == 5
        np.testing.assert_allclose(
            block.cubes,
            original_cubes,
        )

    def test_stack_group_size_even_split(
        self,
        sample_directory,
    ):
        """Stack 4 frames into 2 groups of 2."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5004),
        )
        block.load()
        block.stack_frames(group_size=2)

        assert block.n_files == 2
        np.testing.assert_array_equal(
            block.file_numbers,
            [5001, 5003],
        )
        assert len(block.stacking_groups) == 2
        np.testing.assert_array_equal(
            block.stacking_groups[0],
            [5001, 5002],
        )
        np.testing.assert_array_equal(
            block.stacking_groups[1],
            [5003, 5004],
        )

    def test_stack_remainder_discard(
        self,
        sample_directory,
    ):
        """Discard remainder frames by default."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5005),
        )
        block.load()
        block.stack_frames(group_size=2)

        assert block.n_files == 2
        np.testing.assert_array_equal(
            block.file_numbers,
            [5001, 5003],
        )
        assert len(block.stacking_groups) == 2
        np.testing.assert_array_equal(
            block.stacking_groups[0],
            [5001, 5002],
        )
        np.testing.assert_array_equal(
            block.stacking_groups[1],
            [5003, 5004],
        )

    def test_stack_remainder_keep(self, sample_directory):
        """Keep remainder frames as a smaller final group."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5005),
        )
        block.load()
        block.stack_frames(
            group_size=2,
            remainder="keep",
        )

        assert block.n_files == 3
        np.testing.assert_array_equal(
            block.file_numbers,
            [5001, 5003, 5005],
        )
        assert len(block.stacking_groups) == 3
        np.testing.assert_array_equal(
            block.stacking_groups[0],
            [5001, 5002],
        )
        np.testing.assert_array_equal(
            block.stacking_groups[1],
            [5003, 5004],
        )
        np.testing.assert_array_equal(
            block.stacking_groups[2],
            [5005],
        )

    def test_stack_explicit_groups(self, sample_directory):
        """Stack using explicit file number groups."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5005),
        )
        block.load()
        block.stack_frames(
            groups=[[5001, 5002], [5003, 5004, 5005]],
        )

        assert block.n_files == 2
        np.testing.assert_array_equal(
            block.file_numbers,
            [5001, 5003],
        )
        assert len(block.stacking_groups) == 2
        np.testing.assert_array_equal(
            block.stacking_groups[0],
            [5001, 5002],
        )
        np.testing.assert_array_equal(
            block.stacking_groups[1],
            [5003, 5004, 5005],
        )

    def test_stack_explicit_groups_invalid_file(
        self,
        sci_block,
    ):
        """Raise ValueError for file numbers not in data."""
        sci_block.load()
        with pytest.raises(ValueError, match="not loaded"):
            sci_block.stack_frames(
                groups=[[5001, 9999]],
            )

    def test_stack_median_values(self, sample_directory):
        """Verify median stacking produces correct values."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5003),
        )
        block.load()
        expected = np.median(block.cubes, axis=0)
        block.stack_frames(group_size=3, method="median")

        np.testing.assert_allclose(
            block.cubes[0],
            expected,
        )

    def test_stack_mean_values(self, sample_directory):
        """Verify mean stacking produces correct values."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5003),
        )
        block.load()
        expected = np.mean(block.cubes, axis=0)
        block.stack_frames(group_size=3, method="mean")

        np.testing.assert_allclose(
            block.cubes[0],
            expected,
        )

    def test_stack_preserves_wavelengths(
        self,
        sci_block,
        sample_wavelengths,
    ):
        """Stacking does not modify the wavelength array."""
        sci_block.load()
        sci_block.stack_frames(group_size=3)
        np.testing.assert_allclose(
            sci_block.wavelengths,
            sample_wavelengths,
        )

    def test_stack_preserves_dtype(self, sci_block):
        """Stacked cubes preserve the original dtype."""
        sci_block.load()
        original_dtype = sci_block.cubes.dtype
        sci_block.stack_frames(group_size=3)
        assert sci_block.cubes.dtype == original_dtype

    def test_stack_empty_after_discard(
        self,
        sample_directory,
    ):
        """Raise ValueError when all frames are discarded."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5002),
        )
        block.load()
        with pytest.raises(ValueError, match="No stacking groups"):
            block.stack_frames(
                group_size=5,
                remainder="discard",
            )

    def test_stacking_groups_traceability(
        self,
        sample_directory,
    ):
        """Verify stacking_groups allows full traceability."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5005),
        )
        block.load()
        block.stack_frames(
            group_size=2,
            remainder="keep",
        )

        # Each stacked cube can be traced back.
        all_stacked_files = np.concatenate(block.stacking_groups)
        np.testing.assert_array_equal(
            np.sort(all_stacked_files),
            [5001, 5002, 5003, 5004, 5005],
        )

    def test_summary_shows_stacking_info(
        self,
        sample_directory,
    ):
        """Summary shows stacking details."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5005),
        )
        block.load()
        block.stack_frames(
            group_size=2,
            remainder="keep",
        )
        summary = block.summary()
        assert "stacked" in summary
        assert "[2, 2, 1]" in summary
        assert "method='median'" in summary

    def test_stack_remainder_add(self, sample_directory):
        """Add remainder frames to the last complete group."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5005),
        )
        block.load()
        block.stack_frames(
            group_size=2,
            remainder="add",
        )

        assert block.n_files == 2
        np.testing.assert_array_equal(
            block.file_numbers,
            [5001, 5003],
        )
        assert len(block.stacking_groups) == 2
        np.testing.assert_array_equal(
            block.stacking_groups[0],
            [5001, 5002],
        )
        np.testing.assert_array_equal(
            block.stacking_groups[1],
            [5003, 5004, 5005],
        )

    def test_stack_remainder_add_no_complete_groups(
        self,
        sample_directory,
    ):
        """Handle add when no complete groups exist."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5002),
        )
        block.load()
        block.stack_frames(
            group_size=5,
            remainder="add",
        )

        assert block.n_files == 1
        np.testing.assert_array_equal(
            block.stacking_groups[0],
            [5001, 5002],
        )

    def test_stack_remainder_add_even_split(
        self,
        sample_directory,
    ):
        """Add with even split behaves like normal stacking."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5004),
        )
        block.load()
        block.stack_frames(
            group_size=2,
            remainder="add",
        )

        assert block.n_files == 2
        np.testing.assert_array_equal(
            block.stacking_groups[0],
            [5001, 5002],
        )
        np.testing.assert_array_equal(
            block.stacking_groups[1],
            [5003, 5004],
        )


class TestHeaderMetadata:
    """Tests for header metadata extraction and stacking."""

    def test_metadata_extracted_on_load(self, sci_block):
        """Parallactic angles, altitudes, timestamps extracted."""
        sci_block.load()
        np.testing.assert_allclose(
            sci_block.parallactic_angles,
            [10.0, 20.0, 30.0],
        )
        np.testing.assert_allclose(
            sci_block.altitudes,
            [55.0, 60.0, 65.0],
        )
        assert list(sci_block.timestamps) == [
            "08:00:00.000",
            "08:01:00.000",
            "08:02:00.000",
        ]

    def test_metadata_mean_after_stacking(self, sample_directory):
        """Mean angles/altitudes and mean timestamp after stacking."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5004),
        )
        block.load()
        block.stack_frames(group_size=2)
        np.testing.assert_allclose(block.parallactic_angles, [15.0, 35.0])
        np.testing.assert_allclose(block.altitudes, [57.5, 67.5])
        assert block.timestamps[0] == "08:00:30.000"
        assert block.timestamps[1] == "08:02:30.000"

    def test_metadata_explicit_groups(self, sample_directory):
        """Mean metadata for explicit stacking groups."""
        block = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5001, 5005),
        )
        block.load()
        block.stack_frames(
            groups=[[5001, 5002, 5003], [5004, 5005]],
        )
        np.testing.assert_allclose(block.parallactic_angles, [20.0, 45.0])
        np.testing.assert_allclose(block.altitudes, [60.0, 72.5])
        assert block.timestamps[0] == "08:01:00.000"
        assert block.timestamps[1] == "08:03:30.000"

    def test_metadata_group_size_one(self, sci_block):
        """Stacking with group_size=1 preserves metadata."""
        sci_block.load()
        expected_para = sci_block.parallactic_angles.copy()
        expected_alt = sci_block.altitudes.copy()
        expected_ts = list(sci_block.timestamps)
        sci_block.stack_frames(group_size=1)
        np.testing.assert_allclose(sci_block.parallactic_angles, expected_para)
        np.testing.assert_allclose(sci_block.altitudes, expected_alt)
        assert list(sci_block.timestamps) == expected_ts

    def test_missing_para_warns_and_stores_nan(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Warn and use NaN when LBT_PARA is missing."""
        filepath = tmp_path / "cube_lm_251108_006001.fits"
        write_test_cube(filepath, sample_cube, sample_wavelengths)

        with fits.open(filepath, mode="update") as hdul:
            del hdul[0].header["LBT_PARA"]
            hdul.flush()

        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(6001, 6001)
        )
        with pytest.warns(UserWarning, match="missing.*LBT_PARA"):
            block.load()
        assert np.isnan(block.parallactic_angles[0])

    def test_missing_alt_warns_and_stores_nan(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Warn and use NaN when LBT_ALT is missing."""
        filepath = tmp_path / "cube_lm_251108_006001.fits"
        write_test_cube(filepath, sample_cube, sample_wavelengths)

        with fits.open(filepath, mode="update") as hdul:
            del hdul[0].header["LBT_ALT"]
            hdul.flush()

        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(6001, 6001)
        )
        with pytest.warns(UserWarning, match="missing.*LBT_ALT"):
            block.load()
        assert np.isnan(block.altitudes[0])

    def test_missing_time_warns_and_stores_empty(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Warn and use empty string when TIME-OBS missing."""
        filepath = tmp_path / "cube_lm_251108_006001.fits"
        write_test_cube(filepath, sample_cube, sample_wavelengths)

        with fits.open(filepath, mode="update") as hdul:
            del hdul[0].header["TIME-OBS"]
            hdul.flush()

        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(6001, 6001)
        )
        with pytest.warns(UserWarning, match="missing.*TIME-OBS"):
            block.load()
        assert block.timestamps[0] == ""

    def test_invalid_para_warns_and_stores_nan(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Warn and use NaN when LBT_PARA is non-numeric."""
        filepath = tmp_path / "cube_lm_251108_006001.fits"
        write_test_cube(
            filepath,
            sample_cube,
            sample_wavelengths,
            extra_header={"LBT_PARA": "NOT_A_NUMBER"},
        )
        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(6001, 6001)
        )
        with pytest.warns(UserWarning, match="invalid.*LBT_PARA"):
            block.load()
        assert np.isnan(block.parallactic_angles[0])

    def test_invalid_alt_warns_and_stores_nan(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Warn and use NaN when LBT_ALT is non-numeric."""
        filepath = tmp_path / "cube_lm_251108_006001.fits"
        write_test_cube(
            filepath,
            sample_cube,
            sample_wavelengths,
            extra_header={"LBT_ALT": "BAD"},
        )
        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(6001, 6001)
        )
        with pytest.warns(UserWarning, match="invalid.*LBT_ALT"):
            block.load()
        assert np.isnan(block.altitudes[0])

    def test_nan_propagates_through_stacking(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """NaN in angles/altitudes propagates through mean."""
        for num in [7001, 7002]:
            filepath = tmp_path / f"cube_lm_251108_{num:06d}.fits"
            write_test_cube(
                filepath,
                sample_cube,
                sample_wavelengths,
                extra_header={
                    "LBT_PARA": 25.0,
                    "LBT_ALT": 70.0,
                },
            )

        fp2 = tmp_path / "cube_lm_251108_007002.fits"
        with fits.open(fp2, mode="update") as hdul:
            del hdul[0].header["LBT_PARA"]
            del hdul[0].header["LBT_ALT"]
            hdul.flush()

        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(7001, 7002)
        )
        with pytest.warns(UserWarning):
            block.load()
        block.stack_frames(group_size=2)
        assert np.isnan(block.parallactic_angles[0])
        assert np.isnan(block.altitudes[0])

    def test_mean_timestamp_excludes_empty(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Empty timestamps excluded from mean computation."""
        for num in [7001, 7002]:
            filepath = tmp_path / f"cube_lm_251108_{num:06d}.fits"
            write_test_cube(
                filepath,
                sample_cube,
                sample_wavelengths,
                extra_header={"TIME-OBS": "10:00:00.000"},
            )

        fp2 = tmp_path / "cube_lm_251108_007002.fits"
        with fits.open(fp2, mode="update") as hdul:
            del hdul[0].header["TIME-OBS"]
            hdul.flush()

        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(7001, 7002)
        )
        with pytest.warns(UserWarning, match="missing.*TIME-OBS"):
            block.load()
        block.stack_frames(group_size=2)
        assert block.timestamps[0] == "10:00:00.000"

    def test_mean_timestamp_all_empty_yields_empty(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """All-empty timestamps yield empty string."""
        for num in [7001, 7002]:
            filepath = tmp_path / f"cube_lm_251108_{num:06d}.fits"
            write_test_cube(
                filepath,
                sample_cube,
                sample_wavelengths,
            )

        for num in [7001, 7002]:
            fp = tmp_path / f"cube_lm_251108_{num:06d}.fits"
            with fits.open(fp, mode="update") as hdul:
                del hdul[0].header["TIME-OBS"]
                hdul.flush()

        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(7001, 7002)
        )
        with pytest.warns(UserWarning, match="missing.*TIME-OBS"):
            block.load()
        block.stack_frames(group_size=2)
        assert block.timestamps[0] == ""

    def test_mean_timestamp_malformed_excluded(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Malformed timestamps are blanked at load and excluded."""
        _write_timed_cubes(
            tmp_path,
            sample_cube,
            sample_wavelengths,
            ["10:00:00.000", "BADTIME"],
        )
        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(7001, 7002)
        )
        with pytest.warns(UserWarning, match="invalid.*TIME-OBS"):
            block.load()
        assert block.timestamps[1] == ""
        block.stack_frames(group_size=2)
        assert block.timestamps[0] == "10:00:00.000"

    def test_invalid_time_warns_and_stores_empty(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
    ):
        """Warn and use empty string when TIME-OBS is invalid."""
        _write_timed_cubes(
            tmp_path, sample_cube, sample_wavelengths, ["BADTIME"]
        )
        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(7001, 7001)
        )
        with pytest.warns(UserWarning, match="invalid.*TIME-OBS"):
            block.load()
        assert block.timestamps[0] == ""

    @pytest.mark.parametrize(
        ("times", "expected"),
        [
            (["23:59:00.000", "00:01:00.000"], "00:00:00.000"),
            (["23:59:00.000", "00:03:00.000"], "00:01:00.000"),
            (["23:58:00.000", "00:00:00.000"], "23:59:00.000"),
        ],
        ids=["at_midnight", "after_midnight", "before_midnight"],
    )
    def test_mean_timestamp_across_midnight(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
        times,
        expected,
    ):
        """Group means are unwrapped across midnight."""
        _write_timed_cubes(tmp_path, sample_cube, sample_wavelengths, times)
        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(7001, 7002)
        )
        block.load()
        block.stack_frames(group_size=2)
        assert block.timestamps[0] == expected

    @pytest.mark.parametrize(
        ("time_obs", "expected"),
        [
            ("08:00:59.9996", "08:01:00.000"),
            ("23:59:59.9996", "00:00:00.000"),
        ],
        ids=["minute", "day"],
    )
    def test_mean_timestamp_rounds_to_ms(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
        time_obs,
        expected,
    ):
        """Rounding to milliseconds rolls over minutes and days."""
        _write_timed_cubes(
            tmp_path, sample_cube, sample_wavelengths, [time_obs]
        )
        block = ObservingBlock(
            "SCI", "test", tmp_path, file_range=(7001, 7001)
        )
        block.load()
        block.stack_frames(group_size=1)
        assert block.timestamps[0] == expected


class TestComplexVisibilities:
    """Tests for complex visibility computation."""

    def test_compute_complex_visibilities(self, sci_block):
        """Compute complex visibilities after loading."""
        sci_block.load()
        sci_block.compute_complex_visibilities()
        assert sci_block.complex_visibilities is not None
        n_files, n_wav, ny, nx = sci_block.cubes.shape
        assert sci_block.complex_visibilities.shape == (
            n_files,
            n_wav,
            501,
            501,
        )
        assert np.iscomplexobj(sci_block.complex_visibilities)

    def test_default_n_fft(self, sci_block):
        """Default n_fft produces 501x501 output."""
        sci_block.load()
        sci_block.compute_complex_visibilities()
        assert sci_block.complex_visibilities.shape[-1] == 501
        assert sci_block.complex_visibilities.shape[-2] == 501

    def test_custom_n_fft(self, sci_block):
        """Custom n_fft changes output dimensions."""
        sci_block.load()
        sci_block.compute_complex_visibilities(n_fft=101)
        assert sci_block.complex_visibilities.shape[-1] == 101
        assert sci_block.complex_visibilities.shape[-2] == 101

    def test_even_n_fft_forced_odd(self, sci_block):
        """Even n_fft is forced to next odd value."""
        sci_block.load()
        sci_block.compute_complex_visibilities(n_fft=100)
        assert sci_block.complex_visibilities.shape[-1] == 101
        assert sci_block.complex_visibilities.shape[-2] == 101

    def test_n_fft_too_small(self, sci_block):
        """Raise ValueError if n_fft < spatial dimensions."""
        sci_block.load()
        with pytest.raises(ValueError, match="n_fft"):
            sci_block.compute_complex_visibilities(n_fft=50)

    def test_n_fft_equal_to_cube_size(self, sci_block):
        """n_fft equal to cube size works (no padding)."""
        sci_block.load()
        sci_block.compute_complex_visibilities(n_fft=67)
        n_files, n_wav, ny, nx = sci_block.cubes.shape
        assert sci_block.complex_visibilities.shape == (
            n_files,
            n_wav,
            67,
            67,
        )

    def test_power_computed_by_default(self, sci_block):
        """Power spectra computed by default."""
        sci_block.load()
        sci_block.compute_complex_visibilities()
        assert sci_block.power_spectra is not None
        assert (
            sci_block.power_spectra.shape
            == sci_block.complex_visibilities.shape
        )

    def test_power_not_computed_when_disabled(self, sci_block):
        """Power spectra not computed when disabled."""
        sci_block.load()
        sci_block.compute_complex_visibilities(compute_power=False)
        assert sci_block.complex_visibilities is not None
        assert sci_block.power_spectra is None

    def test_complex_vis_not_loaded(self, sci_block):
        """Raise RuntimeError if not loaded."""
        with pytest.raises(RuntimeError, match="not been loaded"):
            sci_block.compute_complex_visibilities()

    def test_power_equals_abs_squared(self, sci_block):
        """Power spectrum equals |complex_vis|^2."""
        sci_block.load()
        sci_block.compute_complex_visibilities()
        expected = np.abs(sci_block.complex_visibilities) ** 2
        np.testing.assert_allclose(sci_block.power_spectra, expected)

    def test_zero_padding_preserves_total_power(
        self,
        sci_block,
    ):
        """Zero-padding scales total power by (n_fft/n)^2.

        Parseval's theorem: sum |FFT|^2 = N * sum |x|^2.
        The ratio of total power between padded and unpadded
        FFTs equals (n_fft / n_original)^2.
        """
        sci_block.load()

        # Compute without padding.
        sci_block.compute_complex_visibilities(n_fft=67)
        power_no_pad = sci_block.power_spectra[0, 0].sum()

        # Reset and compute with padding.
        sci_block.complex_visibilities = None
        sci_block.power_spectra = None
        sci_block.compute_complex_visibilities(n_fft=501)
        power_padded = sci_block.power_spectra[0, 0].sum()

        # Ratio should be (501/67)^2.
        expected_ratio = (501 / 67) ** 2
        np.testing.assert_allclose(
            power_padded / power_no_pad,
            expected_ratio,
            rtol=1e-10,
        )

    def test_zero_padding_center_pixel_is_total_flux(
        self,
        sci_block,
    ):
        """DC component equals sum of image pixels."""
        sci_block.load()
        sci_block.compute_complex_visibilities(n_fft=501)
        center = 501 // 2
        for w in range(3):
            expected_dc = np.sum(sci_block.cubes[0, w])
            actual_dc = sci_block.complex_visibilities[0, w, center, center]
            np.testing.assert_allclose(
                actual_dc.real,
                expected_dc,
                rtol=1e-10,
            )
            np.testing.assert_allclose(
                actual_dc.imag,
                0.0,
                atol=1e-8,
            )

    def test_n_fft_output_is_always_odd(self, sci_block):
        """Output dimensions are always odd."""
        sci_block.load()
        for n in [67, 100, 128, 256, 500, 501]:
            sci_block.complex_visibilities = None
            sci_block.power_spectra = None
            sci_block.compute_complex_visibilities(n_fft=n)
            assert sci_block.complex_visibilities.shape[-1] % 2 == 1
            assert sci_block.complex_visibilities.shape[-2] % 2 == 1


class TestPowerSpectra:
    """Tests for power spectrum computation."""

    def test_compute_power_spectra(self, sci_block):
        """Compute power spectra after loading."""
        sci_block.load()
        sci_block.compute_power_spectra()
        assert sci_block.power_spectra is not None
        n_files, n_wav, ny, nx = sci_block.cubes.shape
        assert sci_block.power_spectra.shape == (
            n_files,
            n_wav,
            501,
            501,
        )

    def test_power_spectra_custom_n_fft(self, sci_block):
        """Power spectra with custom n_fft."""
        sci_block.load()
        sci_block.compute_power_spectra(n_fft=101)
        assert sci_block.power_spectra.shape[-1] == 101
        assert sci_block.power_spectra.shape[-2] == 101

    def test_power_spectra_computes_complex_vis(self, sci_block):
        """Power spectra triggers complex visibilities computation."""
        sci_block.load()
        sci_block.compute_power_spectra()
        assert sci_block.complex_visibilities is not None

    def test_power_from_existing_complex_vis(self, sci_block):
        """Compute power from pre-existing complex visibilities."""
        sci_block.load()
        sci_block.compute_complex_visibilities(compute_power=False)
        assert sci_block.power_spectra is None
        sci_block.compute_power_spectra()
        assert sci_block.power_spectra is not None

    def test_power_spectra_not_loaded(self, sci_block):
        """Raise RuntimeError if not loaded."""
        with pytest.raises(RuntimeError, match="not been loaded"):
            sci_block.compute_power_spectra()

    def test_power_spectra_nonnegative(self, sci_block):
        """Power spectra are non-negative."""
        sci_block.load()
        sci_block.compute_power_spectra()
        assert np.all(sci_block.power_spectra >= 0)

    def test_power_spectra_dtype(self, sci_block):
        """Power spectra have float dtype."""
        sci_block.load()
        sci_block.compute_power_spectra()
        assert sci_block.power_spectra.dtype == np.float64

    def test_sequence_compute_all_power_spectra(self, sci_block, cal_block):
        """Compute power spectra for all blocks."""
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
            name="test sequence",
        )
        seq.load_all()
        seq.compute_all_power_spectra()
        for block in seq:
            assert block.power_spectra is not None
            n_files = block.cubes.shape[0]
            n_wav = block.cubes.shape[1]
            assert block.power_spectra.shape == (
                n_files,
                n_wav,
                501,
                501,
            )

    def test_sequence_compute_all_power_spectra_custom_n_fft(
        self,
        sci_block,
        cal_block,
    ):
        """Sequence passes n_fft to all blocks."""
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
        )
        seq.load_all()
        seq.compute_all_power_spectra(n_fft=201)
        for block in seq:
            assert block.power_spectra.shape[-1] == 201
            assert block.power_spectra.shape[-2] == 201

    def test_sequence_compute_all_complex_vis(self, sci_block, cal_block):
        """Compute complex visibilities for all blocks."""
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
            name="test sequence",
        )
        seq.load_all()
        seq.compute_all_complex_visibilities()
        for block in seq:
            assert block.complex_visibilities is not None
            assert block.power_spectra is not None

    def test_sequence_compute_all_complex_vis_custom_n_fft(
        self,
        sci_block,
        cal_block,
    ):
        """Sequence passes n_fft to complex visibilities computation."""
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
        )
        seq.load_all()
        seq.compute_all_complex_visibilities(n_fft=101, compute_power=False)
        for block in seq:
            assert block.complex_visibilities.shape[-1] == 101
            assert block.complex_visibilities.shape[-2] == 101

    def test_sequence_complex_vis_no_power(
        self,
        sci_block,
        cal_block,
    ):
        """Compute complex visibilities without power."""
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
        )
        seq.load_all()
        seq.compute_all_complex_visibilities(
            compute_power=False,
        )
        for block in seq:
            assert block.complex_visibilities is not None
            assert block.power_spectra is None

    def test_sequence_skips_unloaded(self, sci_block, cal_block):
        """Skip unloaded blocks without error."""
        sci_block.load()
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
        )
        seq.compute_all_power_spectra()
        assert sci_block.power_spectra is not None
        assert cal_block.power_spectra is None

    def test_sequence_skips_already_computed(self, sci_block):
        """Do not recompute existing power spectra."""
        sci_block.load()
        sci_block.compute_power_spectra()
        original = sci_block.power_spectra.copy()
        seq = ObservingSequence(blocks=[sci_block])
        seq.compute_all_power_spectra()
        np.testing.assert_array_equal(sci_block.power_spectra, original)

    def test_sequence_complex_vis_skips_unloaded(self, sci_block, cal_block):
        """Skip unloaded blocks when computing complex visibility."""
        sci_block.load()
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
        )
        seq.compute_all_complex_visibilities()
        assert sci_block.complex_visibilities is not None
        assert cal_block.complex_visibilities is None


class TestObservingSequence:
    """Tests for the ObservingSequence container."""

    def test_empty_sequence(self):
        """Create an empty sequence."""
        seq = ObservingSequence(name="test sequence")
        assert len(seq) == 0
        assert seq.science_blocks == []
        assert seq.calibrator_blocks == []
        assert seq.targets == []
        assert not seq.is_loaded

    def test_construct_with_blocks(self, sci_block, cal_block):
        """Construct a sequence with a list of blocks."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block],
            name="test sequence",
        )
        assert len(seq) == 2

    def test_add_block(self, sci_block, cal_block):
        """Add blocks to a sequence incrementally."""
        seq = ObservingSequence(name="test sequence")
        seq.add_block(cal_block)
        seq.add_block(sci_block)
        assert len(seq) == 2

    def test_science_blocks(self, sci_block, cal_block):
        """Filter science blocks from the sequence."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block, cal_block],
        )
        sci_blocks = seq.science_blocks
        assert len(sci_blocks) == 1
        assert sci_blocks[0].target == "test target"

    def test_calibrator_blocks(self, sci_block, cal_block):
        """Filter calibrator blocks from the sequence."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block, cal_block],
        )
        cal_blocks = seq.calibrator_blocks
        assert len(cal_blocks) == 2
        assert all(b.target == "test calibrator" for b in cal_blocks)

    def test_targets(self, sci_block, cal_block):
        """Return unique targets in order of first appearance."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block, cal_block],
        )
        assert seq.targets == [
            "test calibrator",
            "test target",
        ]

    def test_get_blocks_by_target(
        self,
        sci_block,
        cal_block,
    ):
        """Filter blocks by target name."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block, cal_block],
        )
        result = seq.get_blocks_by_target("test calibrator")
        assert len(result) == 2

    def test_get_blocks_by_type(
        self,
        sci_block,
        cal_block,
    ):
        """Filter blocks by block type enum."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block, cal_block],
        )
        result = seq.get_blocks_by_type(BlockType.CAL)
        assert len(result) == 2

    def test_get_blocks_by_type_string(
        self,
        sci_block,
        cal_block,
    ):
        """Filter blocks by type using a string."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block, cal_block],
        )
        result = seq.get_blocks_by_type("SCI")
        assert len(result) == 1

    def test_is_loaded_false_when_not_loaded(
        self,
        sci_block,
        cal_block,
    ):
        """Report not loaded when blocks are unloaded."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block],
        )
        assert not seq.is_loaded

    def test_is_loaded_true_after_load_all(
        self,
        sci_block,
        cal_block,
    ):
        """Report loaded after load_all()."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block],
        )
        seq.load_all()
        assert seq.is_loaded

    def test_load_all(self, sci_block, cal_block):
        """Load all blocks via the sequence."""
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
        )
        seq.load_all()
        assert sci_block.is_loaded
        assert cal_block.is_loaded

    def test_load_all_skips_loaded(
        self,
        sci_block,
        cal_block,
    ):
        """Skip already-loaded blocks during load_all()."""
        sci_block.load()
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
        )
        seq.load_all()
        assert sci_block.is_loaded
        assert cal_block.is_loaded

    def test_iteration(self, sci_block, cal_block):
        """Iterate over blocks in sequence order."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block],
        )
        block_list = list(seq)
        assert block_list[0] is cal_block
        assert block_list[1] is sci_block

    def test_indexing(self, sci_block, cal_block):
        """Access blocks by index."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block],
        )
        assert seq[0] is cal_block
        assert seq[1] is sci_block

    def test_summary_unloaded(self, sci_block, cal_block):
        """Generate summary showing unloaded state."""
        seq = ObservingSequence(
            blocks=[cal_block, sci_block],
            name="test sequence",
        )
        summary = seq.summary()
        assert "test sequence" in summary
        assert "test target" in summary
        assert "test calibrator" in summary
        assert "SCI" in summary
        assert "CAL" in summary
        assert "not loaded" in summary
        assert "expected" in summary

    def test_summary_loaded(self, sci_block, cal_block):
        """Summary reflects loaded state after loading."""
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
        )
        seq.load_all()
        summary = seq.summary()
        assert "loaded/expected" in summary
        assert "not loaded" not in summary
        assert "3/3 files" in summary
        assert "2/2 files" in summary

    def test_summary_no_observables_no_extra_line(self, sci_block, cal_block):
        """Sequence summary has no observables line when none exist."""
        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")
        seq.load_all()
        summary = seq.summary()
        assert "Blocks with observables" not in summary

    def test_summary_shows_observables_count(self, sci_block, cal_block):
        """Sequence summary shows count of blocks with observables."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")
        seq.load_all()

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            sci_block.extract_observables(mask=mask, label="raw", mask_dirs={})

        summary = seq.summary()
        assert "Blocks with observables: 1/2" in summary

    def test_summary_all_blocks_with_observables(self, sci_block, cal_block):
        """Full count if all blocks have observables."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")
        seq.load_all()

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            seq.extract_all_observables(mask=mask, mask_dirs={})

        summary = seq.summary()
        assert "Blocks with observables: 2/2" in summary


class TestObservingSequenceIntegration:
    """Integration tests for multi-block sequences."""

    def test_cal_sci_cal_sequence(self, sample_directory):
        """Build a CAL-SCI-CAL sequence."""
        cal1 = ObservingBlock(
            block_type=BlockType.CAL,
            target="test calibrator",
            directory=sample_directory,
            file_range=(5001, 5002),
        )
        sci = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
            file_range=(5003, 5004),
        )
        cal2 = ObservingBlock(
            block_type=BlockType.CAL,
            target="test calibrator",
            directory=sample_directory,
            file_range=(5005, 5005),
        )

        seq = ObservingSequence(
            blocks=[cal1, sci, cal2],
            name="test sequence 1",
        )

        assert len(seq) == 3
        assert len(seq.science_blocks) == 1
        assert len(seq.calibrator_blocks) == 2
        assert seq.targets == [
            "test calibrator",
            "test target",
        ]
        assert seq[0].block_type == BlockType.CAL
        assert seq[1].block_type == BlockType.SCI
        assert seq[2].block_type == BlockType.CAL

    def test_load_cal_sci_cal(self, sample_directory):
        """Load data for a full CAL-SCI-CAL sequence."""
        cal1 = ObservingBlock(
            "CAL",
            "test calibrator",
            sample_directory,
            file_range=(5001, 5002),
        )
        sci = ObservingBlock(
            "SCI",
            "test target",
            sample_directory,
            file_range=(5003, 5004),
        )
        cal2 = ObservingBlock(
            "CAL",
            "test calibrator",
            sample_directory,
            file_range=(5005, 5005),
        )

        seq = ObservingSequence(blocks=[cal1, sci, cal2])
        seq.load_all()

        assert seq.is_loaded
        assert cal1.n_files == 2
        assert sci.n_files == 2
        assert cal2.n_files == 1


class TestObservationDate:
    """Tests for the observation_date attribute."""

    def test_default_is_none(self, sample_directory):
        """Default observation_date is None."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
            file_range=(5001, 5003),
        )
        assert block.observation_date is None

    def test_set_with_date_object(self, sample_directory):
        """Accept datetime.date at construction."""
        date = datetime.date(2024, 11, 8)
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
            file_range=(5001, 5003),
            observation_date=date,
        )
        assert block.observation_date == date

    def test_set_with_iso_string(self, sample_directory):
        """Accept ISO string and auto-convert to date."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
            file_range=(5001, 5003),
            observation_date="2024-11-08",
        )
        assert block.observation_date == datetime.date(2024, 11, 8)
        assert isinstance(block.observation_date, datetime.date)

    def test_invalid_string_raises_valueerror(self, sample_directory):
        """Raise ValueError for non-ISO date string."""
        with pytest.raises(ValueError):
            ObservingBlock(
                block_type=BlockType.SCI,
                target="test target",
                directory=sample_directory,
                file_range=(5001, 5003),
                observation_date="not-a-date",
            )

    def test_invalid_type_raises_typeerror(self, sample_directory):
        """Raise TypeError for unsupported type."""
        with pytest.raises(TypeError):
            ObservingBlock(
                block_type=BlockType.SCI,
                target="test target",
                directory=sample_directory,
                file_range=(5001, 5003),
                observation_date=12345,
            )

    @pytest.mark.parametrize(
        "date_input",
        [
            datetime.date(2024, 11, 8),
            "2024-11-08",
        ],
    )
    def test_sequence_set_observation_date(
        self,
        sci_block,
        cal_block,
        date_input,
    ):
        """Set observation_date on all blocks via sequence."""
        seq = ObservingSequence(
            blocks=[sci_block, cal_block],
            name="test sequence",
        )
        seq.set_observation_date(date_input)
        for block in seq:
            assert block.observation_date == datetime.date(2024, 11, 8)

    def test_sequence_set_observation_date_invalid(self, sci_block):
        """Raise ValueError for invalid string in sequence."""
        seq = ObservingSequence(blocks=[sci_block])
        with pytest.raises(ValueError):
            seq.set_observation_date("bad-date")

    def test_summary_includes_date(self, sample_directory):
        """Summary shows date when set."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
            file_range=(5001, 5003),
            observation_date="2024-11-08",
        )
        assert "2024-11-08" in block.summary()

    def test_preserved_through_load_and_stack(self, sample_directory):
        """observation_date survives load() and stack_frames()."""
        block = ObservingBlock(
            block_type=BlockType.SCI,
            target="test target",
            directory=sample_directory,
            file_range=(5001, 5003),
            observation_date="2024-11-08",
        )
        block.load()
        assert block.observation_date == datetime.date(2024, 11, 8)
        block.stack_frames(group_size=3)
        assert block.observation_date == datetime.date(2024, 11, 8)

    def test_datetime_raises_typeerror(self, sample_directory):
        """Raise TypeError for datetime.datetime (date only)."""
        with pytest.raises(TypeError, match="datetime.datetime"):
            ObservingBlock(
                block_type=BlockType.SCI,
                target="test target",
                directory=sample_directory,
                file_range=(5001, 5003),
                observation_date=datetime.datetime(2024, 11, 8, 12, 30),
            )

    @pytest.mark.parametrize(
        ("times", "expected_day"),
        [
            (["23:59:00.000", "00:01:00.000"], 9),
            (["23:58:00.000", "00:00:00.000"], 8),
        ],
        ids=["mean_after_midnight", "mean_before_midnight"],
    )
    def test_stacking_follows_midnight(
        self,
        tmp_path,
        sample_cube,
        sample_wavelengths,
        times,
        expected_day,
    ):
        """Date advances if the first stacked time passes midnight."""
        _write_timed_cubes(tmp_path, sample_cube, sample_wavelengths, times)
        block = ObservingBlock(
            "SCI",
            "test",
            tmp_path,
            file_range=(7001, 7002),
            observation_date="2026-11-08",
        )
        block.load()
        block.stack_frames(group_size=2)
        assert block.observation_date == datetime.date(2026, 11, expected_day)


class TestExtractObservables:
    """Tests for ObservingBlock.extract_observables."""

    def test_not_loaded_raises_runtime_error(self, sci_block):
        """Raise RuntimeError if block is not loaded."""
        mask = MagicMock()
        with pytest.raises(RuntimeError, match="not been loaded"):
            sci_block.extract_observables(mask=mask)

    def test_unknown_backend_raises_value_error(self, sci_block):
        """Raise ValueError for unrecognized backend."""
        mask = MagicMock()
        sci_block.load()
        with pytest.raises(ValueError, match="Unknown extraction backend"):
            sci_block.extract_observables(mask=mask, backend="nonexistent")

    def test_sampy_backend_stores_observables(self, sci_block):
        """Extraction stores Observables under the given label."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.0]), "cp": {}}

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ) as mock_extract,
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ) as mock_build,
        ):
            sci_block.load()
            sci_block.extract_observables(
                mask=mask, label="raw", backend="sampy", mask_dirs={}
            )

        assert "raw" in sci_block.observables
        assert sci_block.observables["raw"] is mock_obs
        mock_extract.assert_called_once()
        mock_build.assert_called_once_with(sci_block, mask, mock_raw)

    def test_raw_extraction_stored_under_label(self, sci_block):
        """Raw extraction dict stored under label key."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5]), "vis2": {3.5: {}}}

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            sci_block.load()
            sci_block.extract_observables(mask=mask, mask_dirs={})

        assert sci_block._raw_extraction is not None
        assert "raw" in sci_block._raw_extraction
        assert sci_block._raw_extraction["raw"]["backend"] == "sampy"
        assert sci_block._raw_extraction["raw"]["result"] is mock_raw

    def test_raw_extraction_custom_label(self, sci_block):
        """Raw extraction stored under custom label."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            sci_block.load()
            sci_block.extract_observables(
                mask=mask, label="my_extract", mask_dirs={}
            )

        assert "my_extract" in sci_block._raw_extraction
        assert sci_block._raw_extraction["my_extract"]["backend"] == "sampy"
        assert sci_block._raw_extraction["my_extract"]["result"] is mock_raw

    def test_raw_extraction_multiple_labels_coexist(self, sci_block):
        """Multiple raw extractions stored under different labels."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw_1 = {"wavelengths": np.array([3.0])}
        mock_raw_2 = {"wavelengths": np.array([4.0])}

        sci_block.load()

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw_1,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            sci_block.extract_observables(
                mask=mask, label="first", mask_dirs={}
            )

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw_2,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            sci_block.extract_observables(
                mask=mask, label="second", mask_dirs={}
            )

        assert sci_block._raw_extraction["first"]["result"] is mock_raw_1
        assert sci_block._raw_extraction["second"]["result"] is mock_raw_2
        assert sci_block._raw_extraction["first"]["backend"] == "sampy"
        assert sci_block._raw_extraction["second"]["backend"] == "sampy"

    def test_custom_label(self, sci_block):
        """Observables stored under custom label."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            sci_block.load()
            sci_block.extract_observables(
                mask=mask, label="my_label", mask_dirs={}
            )

        assert "my_label" in sci_block.observables
        assert sci_block.observables["my_label"] is mock_obs

    def test_multiple_labels_coexist(self, sci_block):
        """Multiple extractions under different labels coexist."""
        mask = MagicMock()
        mock_obs_1 = MagicMock(spec=Observables)
        mock_obs_2 = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        sci_block.load()

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs_1,
            ),
        ):
            sci_block.extract_observables(
                mask=mask, label="first", mask_dirs={}
            )

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs_2,
            ),
        ):
            sci_block.extract_observables(
                mask=mask, label="second", mask_dirs={}
            )

        assert sci_block.observables["first"] is mock_obs_1
        assert sci_block.observables["second"] is mock_obs_2

    def test_backend_kwargs_forwarded(self, sci_block, single_wavelength):
        """Backend kwargs are forwarded to extract_observables."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([single_wavelength])}

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ) as mock_extract,
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            sci_block.load()
            sci_block.extract_observables(
                mask=mask,
                mask_dirs={"key": "val"},
                nx=256,
                display=True,
            )

        call_kwargs = mock_extract.call_args[1]
        assert call_kwargs["mask_dirs"] == {"key": "val"}
        assert call_kwargs["nx"] == 256
        assert call_kwargs["display"] is True

    def test_observables_dict_empty_by_default(self, sci_block):
        """Observables dict is empty before extraction."""
        assert sci_block.observables == {}

    def test_raw_extraction_none_by_default(self, sci_block):
        """_raw_extraction is None before extraction."""
        assert sci_block._raw_extraction is None


class TestExtractAllObservables:
    """Tests for ObservingSequence.extract_all_observables."""

    def test_extracts_all_loaded_blocks(self, sci_block, cal_block):
        """Extracts observables for all loaded blocks."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")
        seq.load_all()

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            seq.extract_all_observables(mask=mask, mask_dirs={})

        for block in seq:
            assert "raw" in block.observables

    def test_skips_unloaded_blocks(self, sci_block, cal_block):
        """Skips blocks that are not loaded."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        sci_block.load()
        # cal_block not loaded
        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            seq.extract_all_observables(mask=mask, mask_dirs={})

        assert "raw" in sci_block.observables
        assert "raw" not in cal_block.observables

    def test_skips_existing_label(self, sci_block):
        """Skips blocks that already have the given label."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        sci_block.load()
        seq = ObservingSequence(blocks=[sci_block], name="test")

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ) as mock_extract,
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            seq.extract_all_observables(mask=mask, mask_dirs={})
            assert mock_extract.call_count == 1

            # Second call with same label should not extract again
            seq.extract_all_observables(mask=mask, mask_dirs={})
            assert mock_extract.call_count == 1

    def test_custom_label_and_backend(self, sci_block):
        """Passes label and backend to each block."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        sci_block.load()
        seq = ObservingSequence(blocks=[sci_block], name="test")

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ),
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            seq.extract_all_observables(
                mask=mask,
                label="custom",
                backend="sampy",
                mask_dirs={},
            )

        assert "custom" in sci_block.observables

    def test_different_labels_both_extracted(self, sci_block):
        """Different labels trigger separate extractions."""
        mask = MagicMock()
        mock_obs = MagicMock(spec=Observables)
        mock_raw = {"wavelengths": np.array([3.5])}

        sci_block.load()
        seq = ObservingSequence(blocks=[sci_block], name="test")

        with (
            patch(
                "ales_nrm.sampy_interface.extract.extract_observables",
                return_value=mock_raw,
            ) as mock_extract,
            patch(
                "ales_nrm.sampy_interface.extract.build_observables_from_sampy",
                return_value=mock_obs,
            ),
        ):
            seq.extract_all_observables(mask=mask, label="first", mask_dirs={})
            seq.extract_all_observables(
                mask=mask, label="second", mask_dirs={}
            )
            assert mock_extract.call_count == 2

        assert "first" in sci_block.observables
        assert "second" in sci_block.observables


class TestObservingBlockSaveOifits:
    """Tests for ObservingBlock.save_oifits."""

    def test_save_single_label(self, sci_block, tmp_path):
        """Save a single label to OIFITS."""
        sci_block.load()
        mock_obs = MagicMock()
        mock_obs.target = "test_target"
        mock_obs.calibrated = False
        mock_obs.mjd = 60000.0
        mock_obs.time_start = "08:00:00.000"
        sci_block.observables["raw"] = mock_obs

        expected_path = tmp_path / "test.fits"
        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=expected_path,
            ) as mock_write,
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="test.fits",
            ),
        ):
            paths = sci_block.save_oifits(tmp_path, label="raw")

        assert len(paths) == 1
        assert paths[0] == expected_path
        mock_write.assert_called_once()

    def test_save_all_labels(self, sci_block, tmp_path):
        """Save all labels when label is None."""
        sci_block.load()
        mock_obs_raw = MagicMock()
        mock_obs_cal = MagicMock()
        sci_block.observables["raw"] = mock_obs_raw
        sci_block.observables["calibrated"] = mock_obs_cal

        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=tmp_path / "out.fits",
            ),
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            paths = sci_block.save_oifits(tmp_path)

        assert len(paths) == 2

    def test_raises_key_error_missing_label(self, sci_block, tmp_path):
        """Raises KeyError if label not found."""
        sci_block.load()
        sci_block.observables["raw"] = MagicMock()

        with pytest.raises(KeyError, match="nonexistent"):
            sci_block.save_oifits(tmp_path, label="nonexistent")

    def test_raises_value_error_filename_multiple_labels(
        self, sci_block, tmp_path
    ):
        """Raises ValueError if filename with multiple labels."""
        sci_block.load()
        sci_block.observables["raw"] = MagicMock()
        sci_block.observables["cal"] = MagicMock()

        with pytest.raises(ValueError, match="Cannot specify filename"):
            sci_block.save_oifits(tmp_path, filename="explicit.fits")

    def test_explicit_filename_used(self, sci_block, tmp_path):
        """Explicit filename is passed to write_oifits."""
        sci_block.load()
        sci_block.observables["raw"] = MagicMock()

        expected_path = tmp_path / "custom.fits"
        with patch(
            "ales_nrm.io.oifits.write_oifits",
            return_value=expected_path,
        ) as mock_write:
            paths = sci_block.save_oifits(
                tmp_path,
                label="raw",
                filename="custom.fits",
            )

        call_kwargs = mock_write.call_args[1]
        assert call_kwargs["filename"] == "custom.fits"
        assert paths[0] == expected_path

    def test_overwrite_forwarded(self, sci_block, tmp_path):
        """Overwrite parameter is forwarded."""
        sci_block.load()
        sci_block.observables["raw"] = MagicMock()

        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=tmp_path / "out.fits",
            ) as mock_write,
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            sci_block.save_oifits(tmp_path, label="raw", overwrite=True)

        call_kwargs = mock_write.call_args[1]
        assert call_kwargs["overwrite"] is True


class TestObservingSequenceSaveAllOifits:
    """Tests for ObservingSequence.save_all_oifits."""

    def test_save_one_file_per_block(self, sci_block, cal_block, tmp_path):
        """Default: one file per block per label."""
        sci_block.load()
        cal_block.load()
        sci_block.observables["raw"] = MagicMock()
        cal_block.observables["raw"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=tmp_path / "out.fits",
            ),
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            paths = seq.save_all_oifits(tmp_path, label="raw")

        assert len(paths) == 2

    def test_combine_true_single_file(self, sci_block, cal_block, tmp_path):
        """combine=True writes single file with all blocks."""
        sci_block.load()
        cal_block.load()
        mock_obs_sci = MagicMock()
        mock_obs_cal = MagicMock()
        sci_block.observables["raw"] = mock_obs_sci
        cal_block.observables["raw"] = mock_obs_cal

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        expected_path = tmp_path / "combined.fits"
        with patch(
            "ales_nrm.io.oifits.write_oifits",
            return_value=expected_path,
        ) as mock_write:
            paths = seq.save_all_oifits(tmp_path, label="raw", combine=True)

        assert len(paths) == 1
        # write_oifits received a list of observables
        call_args = mock_write.call_args[0]
        assert isinstance(call_args[0], list)
        assert len(call_args[0]) == 2

    def test_filter_by_block_type(self, sci_block, cal_block, tmp_path):
        """Filters by BlockType."""
        sci_block.load()
        cal_block.load()
        sci_block.observables["raw"] = MagicMock()
        cal_block.observables["raw"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=tmp_path / "out.fits",
            ),
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            paths = seq.save_all_oifits(
                tmp_path,
                label="raw",
                block_filter=BlockType.SCI,
            )

        assert len(paths) == 1

    def test_filter_by_block_type_string(self, sci_block, cal_block, tmp_path):
        """Filters by BlockType string value."""
        sci_block.load()
        cal_block.load()
        sci_block.observables["raw"] = MagicMock()
        cal_block.observables["raw"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=tmp_path / "out.fits",
            ),
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            paths = seq.save_all_oifits(
                tmp_path,
                label="raw",
                block_filter="CAL",
            )

        assert len(paths) == 1

    def test_filter_by_target_name(self, sci_block, cal_block, tmp_path):
        """Filters by target name string."""
        sci_block.load()
        cal_block.load()
        sci_block.observables["raw"] = MagicMock()
        cal_block.observables["raw"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=tmp_path / "out.fits",
            ),
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            paths = seq.save_all_oifits(
                tmp_path,
                label="raw",
                block_filter="test target",
            )

        assert len(paths) == 1

    def test_skips_blocks_without_label_with_warning(
        self, sci_block, cal_block, tmp_path
    ):
        """Skips blocks lacking the label, with warning."""
        sci_block.load()
        cal_block.load()
        sci_block.observables["raw"] = MagicMock()
        # cal_block has no "raw" label

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=tmp_path / "out.fits",
            ),
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            with pytest.warns(UserWarning, match="does not have label"):
                paths = seq.save_all_oifits(tmp_path, label="raw")

        assert len(paths) == 1

    def test_returns_list_of_paths(self, sci_block, tmp_path):
        """Returns list of Path objects."""
        sci_block.load()
        sci_block.observables["raw"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block], name="test")

        expected = tmp_path / "out.fits"
        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=expected,
            ),
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            paths = seq.save_all_oifits(tmp_path, label="raw")

        assert all(isinstance(p, Path) for p in paths)

    def test_combine_skips_missing_label_with_warning(
        self, sci_block, cal_block, tmp_path
    ):
        """combine=True skips blocks without label, warning."""
        sci_block.load()
        cal_block.load()
        sci_block.observables["raw"] = MagicMock()
        # cal_block missing "raw"

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with patch(
            "ales_nrm.io.oifits.write_oifits",
            return_value=tmp_path / "out.fits",
        ):
            with pytest.warns(UserWarning, match="does not have label"):
                paths = seq.save_all_oifits(
                    tmp_path, label="raw", combine=True
                )

        assert len(paths) == 1

    def test_save_all_labels_no_label_arg(self, sci_block, tmp_path):
        """When label=None, saves all labels on each block."""
        sci_block.load()
        sci_block.observables["raw"] = MagicMock()
        sci_block.observables["calibrated"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block], name="test")

        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=tmp_path / "out.fits",
            ),
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            paths = seq.save_all_oifits(tmp_path)

        assert len(paths) == 2

    def test_combine_multiple_labels_no_filename(
        self, sci_block, cal_block, tmp_path
    ):
        """combine=True with multiple labels writes per-label files."""
        sci_block.load()
        cal_block.load()
        sci_block.observables["raw"] = MagicMock()
        sci_block.observables["cal"] = MagicMock()
        cal_block.observables["raw"] = MagicMock()
        cal_block.observables["cal"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with patch(
            "ales_nrm.io.oifits.write_oifits",
            return_value=tmp_path / "out.fits",
        ):
            paths = seq.save_all_oifits(tmp_path, combine=True)

        # One combined file per label ("raw" and "cal")
        assert len(paths) == 2

    def test_combine_raises_filename_multiple_labels(
        self, sci_block, tmp_path
    ):
        """combine=True raises if filename + multiple labels."""
        sci_block.load()
        sci_block.observables["raw"] = MagicMock()
        sci_block.observables["cal"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block], name="test")

        with pytest.raises(ValueError, match="Cannot specify filename"):
            seq.save_all_oifits(
                tmp_path,
                combine=True,
                filename="out.fits",
            )

    def test_save_all_skips_empty_observables_silently(
        self, sci_block, cal_block, tmp_path
    ):
        """Blocks with empty observables skipped when label=None."""
        from unittest.mock import MagicMock, patch

        sci_block.load()
        cal_block.load()
        # sci_block has observables, cal_block does not
        sci_block.observables["raw"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with (
            patch(
                "ales_nrm.io.oifits.write_oifits",
                return_value=tmp_path / "out.fits",
            ),
            patch(
                "ales_nrm.io.oifits.generate_oifits_filename",
                return_value="out.fits",
            ),
        ):
            # No warning expected — empty observables is not a
            # warning condition when label=None
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                paths = seq.save_all_oifits(tmp_path)

        assert len(paths) == 1

    def test_combine_all_blocks_missing_label_yields_empty(
        self, sci_block, cal_block, tmp_path
    ):
        """combine=True with no blocks having label returns empty."""
        from unittest.mock import MagicMock

        sci_block.load()
        cal_block.load()
        # Neither block has "missing_label"
        sci_block.observables["raw"] = MagicMock()
        cal_block.observables["raw"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block, cal_block], name="test")

        with pytest.warns(UserWarning, match="does not have label"):
            paths = seq.save_all_oifits(
                tmp_path, label="missing_label", combine=True
            )

        assert len(paths) == 0

    def test_filename_without_combine_raises(self, sci_block, tmp_path):
        """Filename with combine=False raises before writing."""
        sci_block.load()
        sci_block.observables["raw"] = MagicMock()

        seq = ObservingSequence(blocks=[sci_block], name="test")

        with (
            patch("ales_nrm.io.oifits.write_oifits") as mock_write,
            pytest.raises(ValueError, match="only valid with combine=True"),
        ):
            seq.save_all_oifits(tmp_path, filename="out.fits")

        mock_write.assert_not_called()


class TestPlotTransferFunction:
    """Tests for ObservingSequence.plot_transfer_function."""

    COMPUTE = "ales_nrm.transfer_function.compute_band_averaged_series"
    PLOT = "ales_nrm.transfer_function.plot_transfer_function"

    def test_default_compute_arguments(self):
        """Defaults are forwarded to the compute function."""
        seq = ObservingSequence(name="test")
        with (
            patch(self.COMPUTE) as mock_compute,
            patch(self.PLOT),
        ):
            seq.plot_transfer_function()

        mock_compute.assert_called_once_with(
            seq,
            observable="t3phi",
            label="raw",
            wl_min=None,
            wl_max=None,
            use_flags=True,
        )

    def test_custom_compute_arguments(self):
        """Compute arguments are forwarded unchanged."""
        seq = ObservingSequence(name="test")
        with (
            patch(self.COMPUTE) as mock_compute,
            patch(self.PLOT),
        ):
            seq.plot_transfer_function(
                observable="vis2",
                label="calibrated",
                wl_min=3.5,
                wl_max=4.0,
                use_flags=False,
            )

        mock_compute.assert_called_once_with(
            seq,
            observable="vis2",
            label="calibrated",
            wl_min=3.5,
            wl_max=4.0,
            use_flags=False,
        )

    def test_plot_kwargs_forwarded_and_figure_returned(self):
        """Plot kwargs reach the plot function; its figure returns."""
        seq = ObservingSequence(name="test")
        with (
            patch(self.COMPUTE) as mock_compute,
            patch(self.PLOT) as mock_plot,
        ):
            fig = seq.plot_transfer_function(
                time_mode="index",
                ylim=(-1.0, 1.0),
                title="T",
            )

        mock_plot.assert_called_once_with(
            mock_compute.return_value,
            time_mode="index",
            ylim=(-1.0, 1.0),
            title="T",
        )
        assert fig is mock_plot.return_value

    def test_compute_error_propagates(self):
        """Errors from the compute function are not swallowed."""
        seq = ObservingSequence(name="test")
        with (
            patch(self.COMPUTE, side_effect=ValueError("no data")),
            patch(self.PLOT) as mock_plot,
            pytest.raises(ValueError, match="no data"),
        ):
            seq.plot_transfer_function()

        mock_plot.assert_not_called()
