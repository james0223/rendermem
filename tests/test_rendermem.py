"""Fast checks with scripted model replies. No downloads or simulator required."""

import json
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import evaluate
from rendermem.data import check_data
from rendermem.metrics import score_record, summarize
from rendermem.pipeline import answer
from rendermem.scene import Scene, observed_objects, scene_source


class BenchmarkTests(unittest.TestCase):
    def test_missing_adapter_points_to_local_training(self):
        with TemporaryDirectory() as empty:
            with patch("sys.argv", ["evaluate.py", "--adapter", empty]):
                with self.assertRaisesRegex(SystemExit, "python train[.]py"):
                    evaluate.main()

    def test_data(self):
        check_data()
        houses = {"train": {5: {"rooms": []}}}
        self.assertEqual(scene_source("proc_vis", "5", houses), {"rooms": []})
        self.assertEqual(
            scene_source("static", "FloorPlan201_physics", None), "FloorPlan201_physics"
        )

    def test_index_before_filtering(self):
        corners = [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        metadata = [
            {"objectId": raw, "axisAlignedBoundingBox": {"cornerPoints": corners}}
            for raw in ("Chair|a", "Lamp|a", "Chair|b")
        ]
        observed = observed_objects(metadata, ["Chair_1", "Lamp_0"], seed=42, perturb=0)
        self.assertEqual(list(observed), ["Lamp_0", "Chair_1"])
        self.assertEqual(observed["Chair_1"][0], "Chair|b")

    def test_binary_scores_and_macro(self):
        judge = Mock(return_value="1")
        bad = score_record({"error": "invalid JSON"}, judge)
        self.assertEqual(bad["score"], 0)
        judge.assert_not_called()
        rows = [
            {"split": split, "question_type": task, "score": value, "error": None}
            for split, task, value in [
                ("static", "attribute", 1),
                ("static", "attribute", 1),
                ("static", "count", 0),
                ("proc_vis", "visibility", 0),
                ("robo_vis", "visibility", 1),
                ("relative_position", "relative_position", 1),
            ]
        ]
        report = summarize(rows)
        self.assertEqual(report["tasks"]["visibility"]["accuracy"], 0.5)
        self.assertEqual(report["macro_avg"], 0.625)
        self.assertNotIn("macro_avg", summarize(rows[:2]))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.controller = Mock()
        self.controller.step.return_value.metadata = {"lastActionSuccess": True}
        self.controller.step.return_value.third_party_camera_frames = [
            np.zeros((8, 8, 4), np.uint8)
        ]
        objects = {
            "Bed_0": ("Bed|1", {"center": [0, 0, 0], "radius": 1}),
            "Lamp_0": ("Lamp|1", {"center": [0, 0, 4], "radius": 0.5}),
        }
        self.scene = Scene(self.controller, objects, SimpleNamespace(blur=0, ghost=False, seed=42))

    def test_count_skips_renderer(self):
        agent = Mock(return_value='{"answer":"1","to":"","from":""}')
        row = answer("How many beds?", self.scene, agent)
        self.assertEqual(row["prediction"], "1")
        self.controller.step.assert_not_called()
        agent.assert_called_once()

    def test_one_query_surround(self):
        agent = Mock(
            side_effect=['{"answer":"need rendering","to":"Lamp_0","from":"surround"}', "yes"]
        )
        row = answer("Is the lamp on?", self.scene, agent)
        self.assertEqual(row["prediction"], "yes")
        self.assertEqual(agent.call_args.args[0].count("<|image_pad|>"), 8)
        self.assertEqual(len(agent.call_args.kwargs["images"]), 8)

    def test_multistep_directional(self):
        for steps in (2, 3):
            self.controller.reset_mock()
            replies = [{"answer": "need rendering", "reason": ""}]
            if steps == 3:
                replies.append({"mode": "viewpoint-dependent", "reason": ""})
            replies.append({"to": "Lamp_0", "from": "Bed_0", "reason": ""})
            agent = Mock(side_effect=[json.dumps(r) for r in replies] + ["yes"])
            row = answer("Is the lamp visible from the bed?", self.scene, agent, steps)
            self.assertEqual(row["prediction"], "yes")
            self.assertEqual(agent.call_count, steps + 1)
            calls = self.controller.step.call_args_list
            self.assertEqual(
                [c.kwargs["action"] for c in calls],
                ["DisableObject", "UpdateThirdPartyCamera", "EnableObject"],
            )
            self.assertEqual(calls[1].kwargs["position"], {"x": 0, "y": 0, "z": 1})

    def test_invalid_request(self):
        for raw in ["[]", "invalid", '{"answer":"need rendering","to":"Bed_0","from":"Bed_0"}']:
            row = answer("Question?", self.scene, Mock(return_value=raw))
            self.assertTrue(row["error"])
        self.controller.step.assert_not_called()

    def test_restore_source_after_render_error(self):
        event = self.controller.step.return_value
        self.controller.step.side_effect = [event, RuntimeError("renderer"), event]
        with self.assertRaises(RuntimeError):
            self.scene.directional("Bed_0", "Lamp_0")
        self.assertEqual(self.controller.step.call_args.kwargs["action"], "EnableObject")


if __name__ == "__main__":
    unittest.main()
