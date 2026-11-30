"""CLI regression tests using synthetic trial records, without calling a model."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCORER = Path(__file__).resolve().parents[1] / "scripts" / "rank_prompts.py"
DIMENSIONS = ("accuracy", "control", "completeness", "robustness")


def candidate(label):
    return {
        "id": label,
        "prompt": f"Return the requested result. Version {label}.",
        "outputs": {dimension: "pass" for dimension in DIMENSIONS},
    }


def suite(phase="validation", count=1):
    spec = {
        "phase": phase,
        "mode": "target_run",
        "target": "synthetic model records (unit tests)",
        "suite": "acceptance" if phase == "validation" else "development",
        "variants": [candidate(f"V{index:02d}") for index in range(1, count + 1)],
        "checks": [
            {"id": name, "case": name, "dimension": name, "rule": "exact", "expected": "pass"}
            for name in DIMENSIONS
        ],
    }
    if phase == "validation":
        spec["finalist_id"] = "V01"
    elif phase == "comparison":
        spec["optimization"] = {"incumbent_id": "V01", "round": 2}
    else:
        spec["optimization"] = {"round": 1}
    return spec


def invoke(raw=None, file=None):
    command = [sys.executable, "-B", "-X", "utf8", str(SCORER)]
    if file is not None:
        command.append(str(file))
    return subprocess.run(command, input=raw, capture_output=True, encoding="utf-8", timeout=30)


def expand_dimension(spec, dim, count):
    """Create count equally weighted exact checks, starting with the suite's existing one."""
    for num in range(1, count):
        label = f"{dim}_{num}"
        spec["checks"].append({"id": label, "case": label, "dimension": dim,
                               "rule": "exact", "expected": "pass"})
        for variant in spec["variants"]:
            variant["outputs"][label] = "pass"


class ScorerCLI(unittest.TestCase):
    def evaluate(self, spec):
        run = invoke(json.dumps(spec, ensure_ascii=False))
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def rejected(self, raw):
        run = invoke(raw)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertFalse(run.stdout.strip())
        self.assertTrue(run.stderr.strip())
        self.assertNotIn("Traceback", run.stderr)

    def no_recommendation(self, result, action):
        self.assertEqual(result["optimization"]["action"], action)
        self.assertIsNone(result["winner"])
        self.assertIsNone(result["recommended_prompt"])
        self.assertTrue(result["provisional"])

    def test_normal_initial_ranking_and_default_weights(self):
        spec = suite("initial", 3)
        spec["variants"][0]["outputs"]["accuracy"] = "wrong"
        spec["variants"][1]["outputs"]["control"] = "wrong"
        result = self.evaluate(spec)
        self.assertEqual([row["total"] for row in result["ranking"]], [100, 75, 70])
        self.assertEqual(result["winner"], "V03")
        self.assertEqual(result["recommended_prompt"], spec["variants"][2]["prompt"])
        self.assertEqual(result["optimization"]["action"], "validate_finalist")
        self.assertTrue(result["provisional"])

    def test_full_search_twelve_candidates(self):
        spec = suite("initial", 12)
        spec["full_comparison"] = True
        result = self.evaluate(spec)
        self.assertEqual(len(result["ranking"]), 12)
        self.assertEqual(result["winner"], "V01")

    def test_regular_initial_accepts_three_to_nine(self):
        for count in range(3, 10):
            with self.subTest(count=count):
                result = self.evaluate(suite("initial", count))
                self.assertEqual(len(result["ranking"]), count)
        for count in (0, 1, 2, 10, 12, 20, 21):
            with self.subTest(count=count):
                self.rejected(json.dumps(suite("initial", count)))

    def test_explicit_full_initial_accepts_only_ten_to_twenty(self):
        for count in (2, 3, 6, 7, 8, 9, 10, 11, 19, 20, 21):
            with self.subTest(count=count):
                spec = suite("initial", count)
                spec["full_comparison"] = True
                if 10 <= count <= 20:
                    self.assertEqual(len(self.evaluate(spec)["ranking"]), count)
                else:
                    self.rejected(json.dumps(spec))
        for flag in (False, 1, "true", None):
            with self.subTest(flag=flag):
                spec = suite("initial", 12)
                spec["full_comparison"] = flag
                self.rejected(json.dumps(spec))

    def test_comparison_requires_identified_incumbent(self):
        spec = suite("comparison", 2)
        del spec["optimization"]
        self.rejected(json.dumps(spec))
        spec["incumbent_id"] = "V02"
        self.assertEqual(self.evaluate(spec)["winner"], "V02")

    def test_passing_candidate_beats_higher_total_that_misses_floor(self):
        spec = suite("initial", 3)
        for dim, count in (("accuracy", 5), ("robustness", 4)):
            expand_dimension(spec, dim, count)
        spec["variants"][0]["outputs"]["robustness"] = "wrong"
        spec["variants"][1]["outputs"]["accuracy"] = "wrong"
        spec["variants"][2]["outputs"] = dict.fromkeys(spec["variants"][2]["outputs"], "wrong")
        result = self.evaluate(spec)
        self.assertEqual([row["total"] for row in result["ranking"]], [95, 94, 0])
        self.assertEqual(result["winner"], "V02")
        self.assertEqual(result["optimization"]["action"], "validate_finalist")

    def test_utf8_file_argument_and_unicode_prompt(self):
        spec = suite()
        spec["variants"][0]["prompt"] = "按原文填写日期。"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trials.json"
            path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
            run = invoke(file=path)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["recommended_prompt"], "按原文填写日期。")
        self.assertEqual(result["optimization"]["action"], "accept")
        self.assertFalse(result["provisional"])

    def test_hard_failure_excluded_even_above_overall_threshold(self):
        spec = suite()
        spec["weights"] = dict(zip(DIMENSIONS, [40, 1, 39, 20]))
        spec["optimization"] = {"dimension_floor": 0}
        spec["checks"][1]["hard"] = True
        spec["variants"][0]["outputs"]["control"] = "wrong"
        result = self.evaluate(spec)
        row = result["ranking"][0]
        self.assertEqual((row["total"], row["failed_gates"], row["status"]), (99, ["control"], "disqualified"))
        self.no_recommendation(result, "review_failure")

    def test_missing_evidence_nulls_dimension_and_total(self):
        spec = suite()
        spec["checks"][0]["hard"] = True
        del spec["variants"][0]["outputs"]["accuracy"]
        result = self.evaluate(spec)
        row = result["ranking"][0]
        self.assertIsNone(row["scores"]["accuracy"])
        self.assertIsNone(row["total"])
        self.assertEqual(row["scores"]["control"], 100)
        self.assertEqual(row["failed_gates"], [])
        self.assertEqual(row["missing"], ["accuracy"])
        self.no_recommendation(result, "complete_evidence")

    def test_mixed_failed_gate_and_missing_evidence_recorded(self):
        spec = suite()
        spec["checks"][1]["hard"] = True
        spec["variants"][0]["outputs"]["control"] = "wrong"
        del spec["variants"][0]["outputs"]["accuracy"]
        result = self.evaluate(spec)
        row = result["ranking"][0]
        self.assertEqual(row["failed_gates"], ["control"])
        self.assertEqual(row["missing"], ["accuracy"])
        self.assertIsNone(row["total"])
        self.assertIsNone(result["recommended_prompt"])

    def test_finalist_id_mandatory_even_for_one_candidate(self):
        spec = suite()
        del spec["finalist_id"]
        self.rejected(json.dumps(spec))

    def test_unknown_or_conflicting_finalist_rejected(self):
        spec = suite(count=2)
        spec["optimization"] = {"finalist_id": "V02"}
        self.rejected(json.dumps(spec))
        del spec["optimization"]
        spec["finalist_id"] = "V03"
        self.rejected(json.dumps(spec))

    def test_finalist_only_ignores_missing_other_output(self):
        spec = suite(count=2)
        spec["optimization"] = {"finalist_id": "V02"}
        del spec["finalist_id"]
        del spec["variants"][0]["outputs"]
        result = self.evaluate(spec)
        self.assertEqual([row["id"] for row in result["ranking"]], ["V02"])
        self.assertEqual(result["winner"], "V02")
        self.assertEqual(result["optimization"]["action"], "accept")
        self.assertFalse(result["provisional"])

    def test_validation_does_not_choose_another_candidate(self):
        spec = suite(count=2)
        spec["variants"][0]["outputs"]["robustness"] = "wrong"
        result = self.evaluate(spec)
        self.assertEqual([row["id"] for row in result["ranking"]], ["V01"])
        self.assertEqual(result["ranking"][0]["total"], 80)
        self.no_recommendation(result, "review_failure")

    def test_zero_score_validation_with_and_without_optimization(self):
        spec = suite()
        spec["variants"][0]["outputs"] = {name: "wrong" for name in DIMENSIONS}
        for config in (None, {}):
            with self.subTest(config=config):
                if config is not None:
                    spec["optimization"] = config
                result = self.evaluate(spec)
                self.assertEqual(result["ranking"][0]["total"], 0)
                self.no_recommendation(result, "review_failure")

    def test_same_25_point_record_rejected_with_and_without_optimization(self):
        spec = suite()
        outputs = spec["variants"][0]["outputs"]
        for dim in ("accuracy", "completeness", "robustness"):
            outputs[dim] = "wrong"
        without = self.evaluate(spec)
        with_config = self.evaluate({**spec, "optimization": {}})
        self.assertEqual(without, with_config)
        self.assertEqual(without["ranking"][0]["scores"], dict(zip(DIMENSIONS, (0, 100, 0, 0))))
        self.assertEqual(without["ranking"][0]["total"], 25)
        self.assertEqual(without["optimization"]["reason_code"], "validation_failed")
        self.no_recommendation(without, "review_failure")

    def test_90_and_80_are_inclusive_and_settings_can_only_tighten(self):
        spec = suite()
        for dim in ("control", "completeness"):
            expand_dimension(spec, dim, 5)
            spec["variants"][0]["outputs"][dim] = "wrong"
        # Two equally weighted dimensions at 80, other dimensions at 100.
        result = self.evaluate(spec)
        self.assertEqual(result["ranking"][0]["total"], 90)
        self.assertEqual(result["optimization"]["action"], "accept")
        for stricter in ({"target_score": 91}, {"dimension_floor": 81}):
            self.no_recommendation(self.evaluate({**spec, "optimization": stricter}), "review_failure")

        # Every dimension remains at least 80, but total drops to 84.
        expand_dimension(spec, "accuracy", 5)
        spec["variants"][0]["outputs"]["accuracy"] = "wrong"
        result = self.evaluate({**spec, "optimization": {"target_score": 0, "dimension_floor": 0}})
        self.assertEqual(result["ranking"][0]["total"], 84)
        self.assertEqual(result["optimization"]["target_score"], 90)
        self.no_recommendation(result, "review_failure")

    def test_high_total_cannot_override_dimension_floor(self):
        spec = suite()
        expand_dimension(spec, "robustness", 4)
        spec["variants"][0]["outputs"]["robustness"] = "wrong"
        for config in ({}, {"optimization": {"dimension_floor": 0}}):
            result = self.evaluate({**spec, **config})
            self.assertEqual(result["ranking"][0]["total"], 95)
            self.assertEqual(result["ranking"][0]["scores"]["robustness"], 75)
            self.assertEqual(result["optimization"]["dimension_floor"], 80)
            self.no_recommendation(result, "review_failure")

    def test_development_failure_requests_retest(self):
        spec = suite("initial", 3)
        for variant in spec["variants"]:
            variant["outputs"]["robustness"] = "wrong"
        result = self.evaluate(spec)
        self.assertEqual(result["optimization"]["action"], "revise_and_retest")
        self.assertEqual(result["optimization"]["failed_checks"], ["robustness"])
        self.assertTrue(result["provisional"])

    def test_no_improvement_stops_without_passing(self):
        spec = suite("comparison", 2)
        for variant in spec["variants"]:
            variant["outputs"]["robustness"] = "wrong"
        result = self.evaluate(spec)
        self.no_recommendation(result, "review_failure")
        self.assertEqual(result["optimization"]["reason_code"], "no_improvement")
        self.assertEqual(result["optimization"]["focus_candidate"], "V01")

    def test_round_limit_even_with_positive_improvement(self):
        spec = suite("comparison", 2)
        spec["optimization"]["round"] = 3
        for variant in spec["variants"]:
            variant["outputs"]["robustness"] = "wrong"
        spec["variants"][0]["outputs"]["accuracy"] = "wrong"
        result = self.evaluate(spec)
        self.no_recommendation(result, "review_failure")
        self.assertEqual(result["optimization"]["reason_code"], "max_rounds")
        self.assertEqual(result["optimization"]["focus_candidate"], "V02")

    def test_protected_accuracy_rolls_back_to_incumbent(self):
        spec = suite("comparison", 2)
        spec["weights"] = dict(zip(DIMENSIONS, [10, 40, 30, 20]))
        for dim in ("control", "accuracy"):
            expand_dimension(spec, dim, 5)
        spec["variants"][0]["outputs"]["control"] = "wrong"
        spec["variants"][1]["outputs"]["accuracy"] = "wrong"
        result = self.evaluate(spec)
        self.assertEqual([row["total"] for row in result["ranking"]], [98, 92])
        self.assertEqual(result["winner"], "V01")
        self.assertEqual(result["recommended_prompt"], spec["variants"][0]["prompt"])
        self.assertEqual(result["optimization"]["action"], "validate_finalist")
        self.assertTrue(result["provisional"])

    def test_challenger_with_genuine_improvement_advances(self):
        spec = suite("comparison", 2)
        spec["variants"][0]["outputs"]["robustness"] = "wrong"
        result = self.evaluate(spec)
        self.assertEqual(result["winner"], "V02")
        self.assertEqual(result["optimization"]["action"], "validate_finalist")

    def test_sort_uses_unrounded_score(self):
        spec = suite("initial", 3)
        spec["weights"] = dict(zip(DIMENSIONS, [50, 0.01, 0.02, 49.97]))
        spec["variants"][0]["outputs"]["completeness"] = "wrong"
        spec["variants"][1]["outputs"]["control"] = "wrong"
        spec["variants"][2]["outputs"]["robustness"] = "wrong"
        rows = self.evaluate(spec)["ranking"]
        self.assertEqual([row["total"] for row in rows[:2]], [100, 100])
        self.assertEqual([row["id"] for row in rows[:2]], ["V02", "V01"])

    def test_proxy_and_precheck_remain_provisional(self):
        for mode in ("proxy_run", "precheck"):
            with self.subTest(mode=mode):
                spec = suite()
                spec["mode"] = mode
                if mode == "precheck":
                    del spec["variants"][0]["outputs"]
                    spec["variants"][0]["judgments"] = {}
                    for check in spec["checks"]:
                        check.update(case="$prompt", rule="rubric", criterion="Prompt states the requirement.")
                        del check["expected"]
                        spec["variants"][0]["judgments"][check["id"]] = {"score": 1, "evidence": "Quoted line."}
                result = self.evaluate(spec)
                self.assertEqual(result["mode"], mode)
                self.assertEqual(result["winner"], "V01")
                self.assertEqual(result["optimization"]["action"], "report_provisional")
                self.assertTrue(result["provisional"])

    def test_json_schema_equality_numeric_tolerance_and_rubric(self):
        spec = suite()
        spec["checks"] = [
            {"id":"a", "dimension":"accuracy", "case":"frac", "rule":"number_close",
             "expected":1, "tolerance":0.25},
            {"id":"c", "dimension":"control", "case":"doc", "rule":"json_schema", "hard":True,
             "schema":{"type":"array", "items":{"type":"integer"}}},
            {"id":"f", "dimension":"completeness", "case":"doc", "rule":"rubric",
             "criterion":"One point when both entries appear."},
            {"id":"r", "dimension":"robustness", "case":"doc", "rule":"json_equal", "expected":[1, 2]},
        ]
        spec["variants"][0].update(outputs={"frac":"1.25", "doc":"[1,2]"},
                                   judgments={"f":{"score":1, "evidence":"Both entries appear in [1,2]."}})
        result = self.evaluate(spec)
        self.assertEqual(result["optimization"]["action"], "accept")
        self.assertEqual(result["ranking"][0]["total"], 100)
        self.assertEqual(len(result["ranking"][0]["observations"]), 4)
        spec["variants"][0]["outputs"]["doc"] = "[true,2]"
        row = self.evaluate(spec)["ranking"][0]
        self.assertEqual(row["scores"]["robustness"], 0)
        self.assertEqual(row["failed_gates"], ["c"])

    def test_rubric_without_evidence_is_unmeasured(self):
        spec = suite()
        spec["checks"][0] = {"id":"rationale", "dimension":"accuracy", "case":"accuracy",
                             "rule":"rubric", "criterion":"Matches the recorded value."}
        spec["variants"][0]["judgments"] = {"rationale":{"score":1, "evidence":"  "}}
        result = self.evaluate(spec)
        self.assertEqual(result["ranking"][0]["missing"], ["rationale"])
        self.no_recommendation(result, "complete_evidence")

    def test_losing_candidate_missing_evidence_does_not_block(self):
        spec = suite("initial", 3)
        spec["variants"][2]["outputs"] = {"accuracy": "wrong", "control": "wrong", "completeness": "wrong"}
        result = self.evaluate(spec)
        self.assertEqual(result["winner"], "V01")
        self.assertEqual(result["optimization"]["action"], "validate_finalist")
        self.assertEqual(result["optimization"]["unscored_candidates"], ["V03"])
        self.assertEqual(result["ranking"][-1]["status"], "incomplete")

    def test_candidate_that_could_still_win_blocks(self):
        spec = suite("initial", 3)
        spec["variants"][0]["outputs"]["robustness"] = "wrong"
        spec["variants"][1]["outputs"]["robustness"] = "wrong"
        del spec["variants"][2]["outputs"]["robustness"]
        result = self.evaluate(spec)
        self.no_recommendation(result, "complete_evidence")
        self.assertEqual(result["optimization"]["focus_candidate"], "V03")
        self.assertEqual(result["optimization"]["missing_checks"], ["robustness"])

    def test_incomplete_incumbent_blocks_comparison(self):
        spec = suite("comparison", 2)
        spec["variants"][1]["outputs"]["robustness"] = "wrong"
        del spec["variants"][0]["outputs"]["accuracy"]
        self.no_recommendation(self.evaluate(spec), "complete_evidence")

    def test_precheck_rejects_deterministic_rules(self):
        spec = suite()
        spec["mode"] = "precheck"
        spec["variants"][0]["prompt"] = "pass"
        for check in spec["checks"]:
            check["case"] = "$prompt"
        self.rejected(json.dumps(spec))

    def test_zero_weight_marks_dimension_not_applicable(self):
        spec = suite()
        spec["weights"] = dict(zip(DIMENSIONS, (40, 30, 30, 0)))
        spec["checks"] = [c for c in spec["checks"] if c["dimension"] != "robustness"]
        result = self.evaluate(spec)
        row = result["ranking"][0]
        self.assertIsNone(row["scores"]["robustness"])
        self.assertEqual(row["total"], 100)
        self.assertEqual(result["optimization"]["action"], "accept")
        spec["variants"][0]["outputs"]["control"] = "wrong"
        self.no_recommendation(self.evaluate(spec), "review_failure")

    def test_zero_weight_rules(self):
        with_checks = suite()
        with_checks["weights"] = dict(zip(DIMENSIONS, (40, 30, 30, 0)))
        self.rejected(json.dumps(with_checks))
        weighted_without_checks = suite()
        weighted_without_checks["checks"].pop()
        self.rejected(json.dumps(weighted_without_checks))
        single = suite()
        single["weights"] = dict(zip(DIMENSIONS, (100, 0, 0, 0)))
        single["checks"] = single["checks"][:1]
        self.rejected(json.dumps(single))

    def test_coarse_rubric_dimension_is_flagged(self):
        spec = suite()
        spec["checks"][0] = {"id": "a1", "dimension": "accuracy", "case": "accuracy",
                             "rule": "rubric", "criterion": "Matches the source."}
        spec["variants"][0]["judgments"] = {"a1": {"score": 0.5, "evidence": "One of two figures matches."}}
        result = self.evaluate(spec)
        self.assertEqual([w["dimension"] for w in result["warnings"]], ["accuracy"])
        self.assertEqual(result["ranking"][0]["scores"]["accuracy"], 50)
        expand_dimension(spec, "accuracy", 3)
        self.assertEqual(self.evaluate(spec)["warnings"], [])

    def test_duplicate_keys_and_invalid_json_constant_rejected(self):
        self.rejected('{"phase":"initial","phase":"validation"}')
        self.rejected('{"temperature":NaN}')

    def test_invalid_inputs_are_actionable_cli_errors(self):
        for field, value in (("checks", []), ("mode", "simulated"), ("weights", {}),
                             ("variants", [candidate("same"), candidate("same")])):
            with self.subTest(field=field):
                spec = suite()
                spec[field] = value
                self.rejected(json.dumps(spec))


if __name__ == "__main__":
    unittest.main()
