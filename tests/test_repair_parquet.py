"""Synthetic tests for ``scripts/repair_parquet.py``.

The script rewrote 718 production archive files after ``.gitattributes``
CRLF-collapsed their Parquet bytes (see the module docstring), yet had no
test at all: the only evidence it worked was that the archives read again
afterwards.  These tests reproduce the damage synthetically -- write a
healthy archive-shaped Parquet, delete the CR byte of every CRLF pair
exactly as Git's text filter did, assert the file is unreadable, then assert
the repair restores readable bytes (byte-for-byte, in fact).

The frame mimics the real archives (``src/timeseries/store.py`` writes
``timestamp, open, high, low, close, ticker, session`` with snappy +
dictionary encoding): the repair's page validation is column-aware
(timestamps sorted, floats plausible, session strings sorted), so a frame
with different columns would exercise a different, weaker path.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

import repair_parquet as rp  # noqa: E402


def _archive_frame(unit: str = "ms") -> pd.DataFrame:
    """One session of archive-shaped bars, smooth enough to be a real tape."""
    n = 384
    ts = pd.date_range("2026-10-05 13:30", periods=n, freq="min", tz="UTC")
    close = 100 + np.cumsum(np.random.default_rng(1).normal(0, 0.05, n))
    return pd.DataFrame({
        "timestamp": ts.as_unit(unit),
        "open": close,
        "high": close + 0.1,
        "low": close - 0.1,
        "close": close,
        "ticker": "AEP",
        "session": "2026-10-05",
    })


def _write_healthy(tmp_path, unit: str = "ms") -> tuple[pd.DataFrame, bytes]:
    frame = _archive_frame(unit)
    path = tmp_path / "bars.parquet"
    frame.to_parquet(path, compression="snappy", use_dictionary=True)
    return frame, path.read_bytes()


def _crlf_positions(data: bytes) -> list[int]:
    return [i for i in range(len(data) - 1)
            if data[i] == 0x0D and data[i + 1] == 0x0A]


def _collapse_crlf(data: bytes) -> bytes:
    """What Git's text filter did: delete the CR byte of every CRLF pair."""
    return data.replace(b"\r\n", b"\n")


class TestRepairRestoresCollapsedParquet:
    def test_a_healthy_file_is_left_readable_and_untouched(self, tmp_path):
        frame, _ = _write_healthy(tmp_path)
        path = tmp_path / "bars.parquet"
        assert rp._is_readable(str(path))
        out = tmp_path / "out.parquet"
        result = rp.repair_file(str(path), str(out))
        assert result["ok"]
        pd.testing.assert_frame_equal(pd.read_parquet(out), frame)

    @pytest.mark.parametrize("unit", ["ms", "us"])
    def test_deleting_cr_bytes_breaks_the_file_and_repair_restores_it(
            self, tmp_path, unit):
        """The synthetic reproduction of the production incident.

        ``us`` matters: pandas' default timestamp unit is microseconds, and
        the repair's timestamp sanity bound was written for the archives'
        milliseconds -- a microsecond file read as corrupt at the first
        value.  Both units must repair.
        """
        frame, healthy = _write_healthy(tmp_path, unit)
        positions = _crlf_positions(healthy)
        assert positions, "fixture must contain a CRLF pair to collapse"

        corrupt = _collapse_crlf(healthy)
        assert len(corrupt) < len(healthy)
        bad = tmp_path / "corrupt.parquet"
        bad.write_bytes(corrupt)
        assert not rp._is_readable(str(bad)), "collapsed bytes must not read"

        fixed = tmp_path / "fixed.parquet"
        result = rp.repair_file(str(bad), str(fixed))
        assert result["ok"], result
        assert fixed.read_bytes() == healthy
        pd.testing.assert_frame_equal(pd.read_parquet(fixed), frame)

    def test_repair_in_place_replaces_only_after_rereading(self, tmp_path):
        _, healthy = _write_healthy(tmp_path)
        bad = tmp_path / "bars.parquet"
        bad.write_bytes(_collapse_crlf(healthy))
        result = rp._repair_in_place(str(bad))
        assert result["ok"], result
        assert bad.read_bytes() == healthy

    def test_main_repairs_a_corrupt_file_and_reports_success(self, tmp_path):
        _, healthy = _write_healthy(tmp_path)
        bad = tmp_path / "bars.parquet"
        bad.write_bytes(_collapse_crlf(healthy))
        assert rp.main([str(bad)]) == 0
        assert bad.read_bytes() == healthy

    def test_main_dry_run_lists_without_repairing(self, tmp_path):
        _, healthy = _write_healthy(tmp_path)
        bad = tmp_path / "bars.parquet"
        bad.write_bytes(_collapse_crlf(healthy))
        assert rp.main([str(bad), "--dry-run"]) == 1
        assert bad.read_bytes() == _collapse_crlf(healthy)
