from dataclasses import replace

from osgeo import gdal
import pytest


def test_burst_from_zip(bursts):
    assert len(bursts) == 9


@pytest.mark.parametrize("fmt", ["VRT", "GTiff"])
def test_relative_measurement_path(bursts, tmp_path, monkeypatch, fmt):
    work = tmp_path / "scene"
    output = work / "output"
    output.mkdir(parents=True)
    monkeypatch.chdir(work)

    # The same filename relative to the VRT refers to a different raster.
    for directory, value in [(work, 42), (output, 7)]:
        measurement = directory / "swath.tiff"
        ds = gdal.GetDriverByName("GTiff").Create(
            str(measurement), 2, 2, 1, gdal.GDT_CInt16
        )
        ds.GetRasterBand(1).Fill(value)
        ds = None

    burst = replace(
        bursts[0],
        tiff_path="swath.tiff",
        shape=(2, 2),
        first_valid_line=0,
        last_valid_line=1,
        first_valid_sample=0,
        last_valid_sample=1,
    )
    burst.slc_to_file(str(output / "burst"), fmt=fmt)
    monkeypatch.chdir(tmp_path)
    moved = work.rename(tmp_path / "moved")
    raster = gdal.Open(str(moved / "output" / "burst"))
    assert (raster.ReadAsArray() == 42).all()
