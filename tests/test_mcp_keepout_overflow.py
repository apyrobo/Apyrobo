"""apyrobo mcp keepout: an overflowing span or resolution gives the pixel-limit error."""

from __future__ import annotations

import subprocess
import sys

import pytest

from apyrobo.mcp_keepout import MAX_PIXELS, build_mask


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "apyrobo", "mcp", "keepout", *args],
        capture_output=True, text=True, timeout=60,
    )


def rect(x_min: float, y_min: float, x_max: float, y_max: float) -> dict:
    return {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}


@pytest.mark.parametrize(
    "zones, resolution",
    [
        ([rect(-1e308, 0, 1e308, 1)], 0.05),  # x span overflows to inf
        ([rect(0, -1e308, 1, 1e308)], 0.05),  # y span overflows to inf
        ([rect(0, 0, 1, 1)], 1e-320),  # a subnormal resolution divides to inf
    ],
)
def test_overflowing_quotient_raises_the_pixel_limit_error(zones, resolution):
    with pytest.raises(ValueError, match=f"over the {MAX_PIXELS} pixel limit"):
        build_mask(zones, resolution)


def test_large_but_finite_mask_still_names_its_size():
    with pytest.raises(ValueError, match=r"a \d+ x \d+ mask is over the"):
        build_mask([rect(0, 0, 1e6, 1e6)], 0.05)


@pytest.mark.parametrize(
    "args",
    [
        ("--no-go=-1e308,0,1e308,1",),
        ("--no-go", "0,0,1,1", "--resolution", "1e-320"),
    ],
)
def test_cli_exits_with_one_line_naming_the_limit(tmp_path, args):
    out = tmp_path / "masks"
    result = run_cli(*args, "--out", str(out))
    assert result.returncode == 1
    line = result.stderr.strip()
    assert "\n" not in line
    assert line.startswith("Error: ")
    assert f"{MAX_PIXELS} pixel limit" in line
    assert "Traceback" not in result.stderr
    assert "OverflowError" not in result.stderr
    assert result.stdout == ""
    assert not (out / "keepout_mask.pgm").exists()
