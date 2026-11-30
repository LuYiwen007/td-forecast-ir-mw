"""Small synthetic checks for labels, masking, coordinate mapping and leakage."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from tdforecast.manifest import (parse_filename, lonlat_to_xy, xy_to_lonlat,
                                 read_best_tracks, _target, DEFAULT_GEO,
                                 audit_omitted_current_td)
from tdforecast.data import TDForecastDataset, compute_train_statistics, collate_samples


class DataTests(unittest.TestCase):
    def test_read_only_omitted_td_audit(self):
        systems = [{"track_id": "2001"}]
        tracks = {
            "2001": {"name": "LISTED", "records": {"2020010200":
                {"grade": 2, "longitude": 130., "latitude": 20.}}},
            "2002": {"name": "WEAKENED", "records": {
                "2020010100": {"grade": 3, "longitude": 130., "latitude": 20.},
                "2020010200": {"grade": 2, "longitude": 131., "latitude": 21.}}},
            "2003": {"name": "OUTSIDE", "records": {"2020010200":
                {"grade": 2, "longitude": 190., "latitude": 20.}}}}
        audit = audit_omitted_current_td(systems, "2020010200", tracks, DEFAULT_GEO)
        self.assertEqual([row["track_id"] for row in audit], ["2002"])
        self.assertTrue(audit[0]["previously_grade_3_to_5"])
        self.assertEqual(systems, [{"track_id": "2001"}])

    def test_multi_system_filename_and_geo(self):
        stem = "NWP2215_TALAS_0_2022092112_13_24.4_139.7_NWP2216_NORU_2_2022092112_13_17.6_133.7"
        systems = parse_filename(stem)
        self.assertEqual([s["track_id"] for s in systems], ["2215", "2216"])
        self.assertEqual(systems[0]["timestamp"], "2022092112")
        xy = lonlat_to_xy(127.6, 19.6)
        np.testing.assert_allclose(xy, [.2657142857, .5057142857])
        np.testing.assert_allclose(xy_to_lonlat(*xy), [127.6, 19.6])

    def test_future_missing_and_zero_wind(self):
        system = {"track_id": "1606", "name": "CONSON"}
        current = {"longitude": 160.8, "latitude": 17., "grade": 2}
        track = {"records": {}, "last_timestamp": "2016080818", "end_flag": "0"}
        target = _target(system, track, current, "2016080912", DEFAULT_GEO)
        self.assertFalse(target["future_grade_valid"])
        self.assertFalse(target["future_position_valid"])
        self.assertEqual(target["future_grade_index"], -1)
        self.assertEqual(target["future_status"], "track_ended_dissipation")

    def test_out_of_view_is_still_valid_position(self):
        system = {"track_id": "1606", "name": "CONSON"}
        current = {"longitude": 178., "latitude": 17., "grade": 2}
        future = {"longitude": 180., "latitude": 17., "grade": 3, "wind_kt": 35}
        track = {"records": {"2016080912": future},
                 "last_timestamp": "2016080912", "end_flag": "0"}
        target = _target(system, track, current, "2016080912", DEFAULT_GEO)
        self.assertTrue(target["future_position_valid"])
        self.assertFalse(target["future_in_view"])
        self.assertGreater(target["future_xy_norm"][0], 1)

    def test_fixed_width_best_track(self):
        text = ("66666 1606  002 0010 1606 0 6               CONSON              20160915        \n"
                "16080812 002 2 170 1608 1004     000                                            \n"
                "16080912 002 3 170 1570 1000     035                                            \n")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.txt"
            path.write_text(text)
            records = read_best_tracks(path)["1606"]["records"]
            self.assertIsNone(records["2016080812"]["wind_kt"])
            self.assertEqual(records["2016080912"]["wind_kt"], 35)
            self.assertEqual(records["2016080912"]["grade"], 3)

    def test_loader_and_train_only_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ir = root / "ir.npy"
            np.save(ir, np.full((7, 640, 640), .5, np.float32))
            paths = []
            for product in range(8):
                image = np.full((640, 640, 3), [51, 102, 153], np.uint8)
                image[:320] = 255
                p = root / f"mw{product}.png"
                Image.fromarray(image).save(p)
                paths.append(str(p))
            row = {"sample_id": "sample", "split": "train", "timestamp": "2020010100",
                   "future_timestamp": "2020010200", "ir_path": str(ir), "mw_paths": paths,
                   "geo": DEFAULT_GEO, "history_hours": 12, "current_frame_index": 0,
                   "mw_product_ids": [2, 3, 4, 5, 6, 7, 16, 18], "targets": []}
            manifest = root / "train.jsonl"
            manifest.write_text(json.dumps(row) + "\n")
            dataset = TDForecastDataset(manifest, image_size=64)
            sample = dataset[0]
            self.assertEqual(sample["ir"].shape, (7, 64, 64))
            self.assertEqual(sample["mw"].shape, (24, 64, 64))
            self.assertEqual(sample["mw_mask"].shape, (8, 64, 64))
            self.assertEqual(float(sample["mw_mask"][:, :32].sum()), 0)
            self.assertEqual(float(sample["mw"][:, :31].sum()), 0)
            np.testing.assert_allclose(sample["mw"][:3, 40, 40], [.2, .4, .6])
            self.assertEqual(collate_samples([sample])["ir"].shape, (1, 7, 64, 64))
            stats = compute_train_statistics(manifest, root / "stats.json", image_size=640)
            np.testing.assert_allclose(stats["ir_mean"], [.5] * 7)
            np.testing.assert_allclose(stats["mw_mean"][:3], [.2, .4, .6], atol=1e-6)
            row["split"] = "val"
            manifest.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                compute_train_statistics(manifest, root / "bad.json")


if __name__ == "__main__":
    unittest.main()
