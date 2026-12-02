import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyze_exdark import (
    choose_examples,
    lighting_summary,
    paired_recall_summary,
    read_manifest,
    validate_runs,
)


class TestExDarkAnalysis(unittest.TestCase):
    def test_lighting_summary_counts_empty_images_and_detections(self):
        images = {
            "a.jpg": {"lighting": "low", "vehicles": "2"},
            "b.jpg": {"lighting": "low", "vehicles": "0"},
            "c.jpg": {"lighting": "ambient", "vehicles": "1"},
        }
        detections = {
            "none": defaultdict(list, {"a.jpg": [{"correct": "1"}],
                                       "b.jpg": [{"correct": "0"}]}),
            "clahe": defaultdict(list, {"a.jpg": [{"correct": "1"}, {"correct": "1"}]}),
            "lime": defaultdict(list, {"c.jpg": [{"correct": "1"}]}),
        }

        groups = {row["lighting"]: row for row in lighting_summary(images, detections)}

        self.assertEqual(groups["low"]["images"], 2)
        self.assertEqual(groups["low"]["gt_boxes"], 2)
        self.assertEqual(groups["low"]["none_tp"], 1)
        self.assertEqual(groups["low"]["none_fp"], 1)
        self.assertEqual(groups["low"]["none_recall"], 0.5)
        self.assertEqual(groups["low"]["clahe_recall"], 1.0)
        self.assertEqual(groups["ambient"]["lime_recall"], 1.0)


    def test_choose_examples_uses_paired_counts_without_duplicates(self):
        images = {name: {} for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg")}
        detections = {
            "none": defaultdict(list, {"a.jpg": [{"correct": "1"}]}),
            "lime": defaultdict(list, {"b.jpg": [{"correct": "1"}],
                                      "c.jpg": [{"correct": "0"}]}),
        }

        selected = choose_examples(images, detections, seed=455, per_category=1)

        self.assertEqual(selected, [
            ("baseline_more_tp", "a.jpg"),
            ("lime_more_tp", "b.jpg"),
            ("lime_false_positive", "c.jpg"),
            ("random", "d.jpg"),
        ])

    def test_paired_recall_uses_image_level_counts(self):
        images = {"a.jpg": {"vehicles": "2"}, "b.jpg": {"vehicles": "1"}}
        detections = {
            "none": defaultdict(list, {"a.jpg": [{"correct": "1"}]}),
            "clahe": defaultdict(list, {"a.jpg": [{"correct": "1"}, {"correct": "1"}]}),
            "lime": defaultdict(list, {"b.jpg": [{"correct": "1"}]}),
        }

        rows = {row["method"]: row for row in paired_recall_summary(
            images, detections, replicates=100
        )}

        self.assertAlmostEqual(rows["clahe"]["recall_difference"], 1 / 3)
        self.assertEqual(rows["lime"]["recall_difference"], 0)
        self.assertEqual(rows["lime"]["baseline_more_tp_images"], 1)
        self.assertEqual(rows["lime"]["method_more_tp_images"], 1)


    def test_manifest_rejects_duplicate_image_names(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            path.write_text(
                "image,split\nimages/test/a.jpg,test\nother/test/a.jpg,test\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate image names"):
                read_manifest(path, "test")

    def test_validate_runs_rejects_mismatched_detection_count(self):
        images = {"a.jpg": {"vehicles": "1"}}
        detections = {
            method: defaultdict(list, {"a.jpg": [{"correct": "1"}]})
            for method in ("none", "clahe", "lime")
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.csv"
            path.write_text(
                "name,dataset,split,enhance,model,conf,images,gt_boxes,detections,recall\n"
                "exdark_test_none,exdark,test,none,yolov8n.pt,0.25,1,1,1,1.0\n"
                "exdark_test_clahe,exdark,test,clahe,yolov8n.pt,0.25,1,1,1,1.0\n"
                "exdark_test_lime,exdark,test,lime,yolov8n.pt,0.25,1,1,0,1.0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "summary does not match"):
                validate_runs(path, images, detections)


if __name__ == "__main__":
    unittest.main()
