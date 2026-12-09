from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from modules.hfss_backscatter import (  # noqa: E402
    BackscatterResult,
    FrequencySweep,
    PlaneWaveSweep,
    _freq_labels,
    _phi_pair,
    _select_polar_frequencies,
    _signed_cut,
    _split_freq,
    export_pattern_csv,
    has_open_boundary,
    rebuild_open_region,
    replace_plane_wave_sweep,
    strip_periodic_boundaries,
    to_dbsm,
)


class _FakeLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass


class _FakeBoundary:
    def __init__(self, name, bound_type, delete_ok=True):
        self.name = name
        self.type = bound_type
        self.deleted = False
        self._delete_ok = delete_ok

    def delete(self):
        self.deleted = self._delete_ok
        return self._delete_ok


class _FakeModeler:
    def __init__(self, object_names=()):
        self.object_names = list(object_names)
        self.deleted = []

    def delete(self, name):
        self.deleted.append(name)
        self.object_names.remove(name)
        return True


class _FakeHfss:
    def __init__(self, boundaries, object_names=()):
        self.boundaries = boundaries
        self.logger = _FakeLogger()
        self.modeler = _FakeModeler(object_names)
        self.open_region_calls = []
        self.plane_wave_calls = []

    def create_open_region(self, frequency):
        self.open_region_calls.append(frequency)
        return True

    def plane_wave(self, **kwargs):
        self.plane_wave_calls.append(kwargs)
        return object()


class PlaneWaveSweepTests(unittest.TestCase):
    def test_angle_grids(self):
        sweep = PlaneWaveSweep(theta_start=90, theta_stop=180, theta_points=4,
                               phi_start=0, phi_stop=180, phi_points=2)
        self.assertEqual(sweep.theta_values(), [90.0, 120.0, 150.0, 180.0])
        self.assertEqual(sweep.phi_values(), [0.0, 180.0])

    def test_default_full_cut(self):
        sweep = PlaneWaveSweep()
        thetas = sweep.theta_values()
        self.assertEqual(len(thetas), 37)
        self.assertEqual(thetas[0], 0.0)
        self.assertEqual(thetas[-1], 180.0)
        self.assertAlmostEqual(thetas[1] - thetas[0], 5.0)

    def test_single_point_grid(self):
        sweep = PlaneWaveSweep(phi_start=45, phi_stop=45, phi_points=1)
        self.assertEqual(sweep.phi_values(), [45.0])


class FrequencySweepTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(FrequencySweep("2GHz", "4GHz", 11).split(), (2.0, 4.0, "GHz"))
        self.assertEqual(FrequencySweep("500MHz", "900MHz", 5).split(), (500.0, 900.0, "MHz"))

    def test_split_unit_mismatch(self):
        with self.assertRaises(ValueError):
            FrequencySweep("2GHz", "4000MHz", 11).split()

    def test_split_freq_parser(self):
        self.assertEqual(_split_freq("2.5GHz"), (2.5, "GHz"))
        self.assertEqual(_split_freq(" 77 GHz "), (77.0, "GHz"))
        with self.assertRaises(ValueError):
            _split_freq("not-a-freq")


class DbsmTests(unittest.TestCase):
    def test_positive_value(self):
        self.assertAlmostEqual(to_dbsm(1.0), 0.0)
        self.assertAlmostEqual(to_dbsm(0.01), -20.0)

    def test_nonpositive_values_floor(self):
        self.assertEqual(to_dbsm(0.0), -200.0)
        self.assertEqual(to_dbsm(-1.0), -200.0)
        self.assertEqual(to_dbsm(None), -200.0)


class BoundaryPrepTests(unittest.TestCase):
    def test_strip_periodic_removes_only_periodic(self):
        keep = _FakeBoundary("Rad1", "Radiation")
        lattice = _FakeBoundary("LatticePair1", "Lattice Pair")
        floquet = _FakeBoundary("FloquetPort1", "Floquet Port")
        hfss = _FakeHfss([keep, lattice, floquet])
        removed = strip_periodic_boundaries(hfss)
        self.assertEqual(removed, ["LatticePair1", "FloquetPort1"])
        self.assertTrue(lattice.deleted)
        self.assertTrue(floquet.deleted)
        self.assertFalse(keep.deleted)

    def test_strip_periodic_raises_on_failed_delete(self):
        bad = _FakeBoundary("LatticePair1", "Lattice Pair", delete_ok=False)
        with self.assertRaises(RuntimeError):
            strip_periodic_boundaries(_FakeHfss([bad]))

    def test_has_open_boundary(self):
        self.assertTrue(has_open_boundary(_FakeHfss([_FakeBoundary("R", "Radiation")])))
        self.assertFalse(has_open_boundary(_FakeHfss([_FakeBoundary("L", "Lattice Pair")])))


class PlaneWaveReplaceTests(unittest.TestCase):
    def test_replace_deletes_all_plane_waves(self):
        ours = _FakeBoundary("BackscatterPW", "Plane Incident Wave")
        other = _FakeBoundary("StrayWave", "Plane Incident Wave")
        rad = _FakeBoundary("Rad1", "Radiation")
        hfss = _FakeHfss([ours, other, rad])
        sweep = PlaneWaveSweep()
        replace_plane_wave_sweep(hfss, sweep)
        self.assertTrue(ours.deleted)
        self.assertTrue(other.deleted)  # a leftover wave would superpose
        self.assertFalse(rad.deleted)
        self.assertEqual(len(hfss.plane_wave_calls), 1)

    def test_replace_raises_on_failed_delete(self):
        bad = _FakeBoundary("BackscatterPW", "Plane Incident Wave", delete_ok=False)
        with self.assertRaises(RuntimeError):
            replace_plane_wave_sweep(_FakeHfss([bad]), PlaneWaveSweep())


class RebuildOpenRegionTests(unittest.TestCase):
    def test_rebuild_deletes_radiation_and_region_then_recreates(self):
        rad = _FakeBoundary("Open1", "Radiation")
        hfss = _FakeHfss([rad], object_names=["Region", "Radiator"])
        self.assertTrue(rebuild_open_region(hfss, "2GHz"))
        self.assertTrue(rad.deleted)
        self.assertEqual(hfss.modeler.deleted, ["Region"])
        self.assertEqual(hfss.open_region_calls, ["2GHz"])

    def test_rebuild_refuses_with_pml_present(self):
        rad = _FakeBoundary("Open1", "Radiation")
        pml = _FakeBoundary("PML1", "PML")
        hfss = _FakeHfss([rad, pml], object_names=["Region"])
        with self.assertRaises(RuntimeError):
            rebuild_open_region(hfss, "2GHz")
        # nothing may be deleted when refusing, or faces silently become PEC
        self.assertFalse(rad.deleted)
        self.assertEqual(hfss.modeler.deleted, [])

    def test_rebuild_raises_on_failed_delete(self):
        bad = _FakeBoundary("Open1", "Radiation", delete_ok=False)
        with self.assertRaises(RuntimeError):
            rebuild_open_region(_FakeHfss([bad]), "2GHz")


class FreqLabelTests(unittest.TestCase):
    def test_normalizes_float_artifacts(self):
        labels = _freq_labels([2.0, 2.2000000000000002, 2.4], "GHz")
        self.assertEqual(labels, ["2GHz", "2.2GHz", "2.4GHz"])

    def test_close_frequencies_stay_unique(self):
        values = [5.8, 5.8000025, 5.800005, 5.8000075, 5.80001]
        labels = _freq_labels(values, "GHz")
        self.assertEqual(len(set(labels)), len(values))
        self.assertEqual(labels[0], "5.8GHz")


class CutGeometryTests(unittest.TestCase):
    def test_phi_pair_detection(self):
        self.assertEqual(_phi_pair(["0deg", "180deg"]), ("0deg", "180deg"))
        self.assertEqual(_phi_pair(["90deg", "270deg"]), ("90deg", "270deg"))
        self.assertIsNone(_phi_pair(["0deg", "90deg"]))
        self.assertIsNone(_phi_pair(["0deg"]))
        self.assertIsNone(_phi_pair(["0deg", "90deg", "180deg"]))

    def test_signed_cut_combines_pair(self):
        theta = [90.0, 135.0, 180.0]
        cuts = {"0deg": [-60.0, -50.0, -40.0], "180deg": [-61.0, -51.0, -40.0]}
        angles, values = _signed_cut(theta, cuts, ("0deg", "180deg"))
        # alpha = 180 - theta: +side (phi=0) gives 90, 45, 0; -side gives -90, -45, -0
        self.assertEqual(angles, [-90.0, -45.0, 0.0, 0.0, 45.0, 90.0])
        self.assertEqual(values[0], -61.0)   # theta=90 on the phi=180 side
        self.assertEqual(values[-1], -60.0)  # theta=90 on the phi=0 side

    def test_select_polar_frequencies(self):
        freqs = [f"{v}GHz" for v in range(11)]
        selected = _select_polar_frequencies(freqs)
        self.assertLessEqual(len(selected), 6)
        self.assertEqual(selected[0], "0GHz")
        self.assertEqual(selected[-1], "10GHz")
        short = ["2GHz", "3GHz"]
        self.assertEqual(_select_polar_frequencies(short), short)


class ExportTests(unittest.TestCase):
    def _result(self):
        return BackscatterResult(
            expression="MonostaticRCSTotal",
            frequencies=["2GHz", "3GHz"],
            theta_deg=[90.0, 135.0, 180.0],
            cuts_dbsm={
                "2GHz": {"0deg": [-30.0, -20.0, -10.0], "180deg": [-31.0, -21.0, -11.0]},
                "3GHz": {"0deg": [-32.0, -22.0, -12.0], "180deg": [-33.0, -23.0, -13.0]},
            },
        )

    def test_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = export_pattern_csv(self._result(), Path(tmp) / "pattern.csv")
            with open(path, newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(len(rows), 7)  # header + 2 freqs x 3 thetas
        self.assertEqual(rows[0][:2], ["Freq", "IWaveTheta_deg"])
        self.assertIn("IWavePhi=0deg", rows[0][2])
        self.assertEqual(rows[1][0], "2GHz")
        self.assertEqual(rows[4][0], "3GHz")
        self.assertEqual(float(rows[6][3]), -13.0)

    def test_frequency_span(self):
        self.assertEqual(self._result().frequency_span(), "2GHz..3GHz (2 pts)")
        single = BackscatterResult(expression="x", frequencies=["3.2GHz"])
        self.assertEqual(single.frequency_span(), "3.2GHz")
        self.assertEqual(BackscatterResult(expression="x").frequency_span(), "")

    def test_phi_labels(self):
        self.assertEqual(self._result().phi_labels, ["0deg", "180deg"])


if __name__ == "__main__":
    unittest.main()
