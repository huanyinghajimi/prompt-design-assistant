#!/usr/bin/env python3
"""Grade recorded prompt trials with a fixed set of checks. Read JSON from a file or stdin."""

import argparse
import json
import math
import sys
from pathlib import Path

DIMENSIONS = ("accuracy", "control", "completeness", "robustness")
DEFAULT_WEIGHTS = dict(zip(DIMENSIONS, (30, 25, 25, 20)))
MIN_TOTAL_SCORE = 90
MIN_DIMENSION_SCORE = 80


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def finite_float(value):
    number = float(value)
    require(math.isfinite(number), f"Number outside the supported range: {value}")
    return number


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json(value):
    return json.loads(value, parse_float=finite_float, parse_constant=reject_constant, object_pairs_hook=unique_keys)


def finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def json_equal(a, b):
    if finite_number(a) and finite_number(b):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    return a == b


def build_checks(spec):
    checks = spec["checks"]
    require(isinstance(checks, list) and checks, "Supply the fixed checks for this suite")
    seen = set()
    prepared = []
    for entry in checks:
        require(isinstance(entry, dict), "Each check must be an object")
        check = entry.copy()
        key = check["id"]
        require(isinstance(key, str) and key.strip() and key not in seen, f"Invalid or duplicate check: {key}")
        seen.add(key)
        require(check["dimension"] in DIMENSIONS, f"Unknown dimension for {key}")
        require(type(check.get("hard", False)) is bool, f"hard must be true or false: {key}")
        require(isinstance(check.get("case"), str) and check["case"].strip(), f"Missing case: {key}")
        require((check["case"] == "$prompt") == (spec["mode"] == "precheck"),
                f"Use $prompt only for precheck and case IDs for runs: {key}")
        rule = check["rule"]
        require(rule in {"json_equal", "json_schema", "exact", "number_close", "rubric"}, f"Unknown rule: {rule}")
        if rule in {"json_equal", "exact", "number_close"}:
            require("expected" in check, f"Missing expected value: {key}")
        if rule == "exact":
            require(isinstance(check["expected"], str), f"Expected text for {key}")
        elif rule == "number_close":
            tolerance = check.get("tolerance", 0)
            require(finite_number(check["expected"]) and finite_number(tolerance) and tolerance >= 0,
                    f"Supply a finite reference number and nonnegative absolute tolerance: {key}")
        elif rule == "rubric":
            require(isinstance(check.get("criterion"), str) and check["criterion"].strip(), f"Missing rubric: {key}")
        elif rule == "json_schema":
            from jsonschema.exceptions import SchemaError
            from jsonschema.validators import validator_for
            from referencing import Registry

            schema = check["schema"]
            require(isinstance(schema, (dict, bool)), f"Expected a JSON schema for {key}")
            if isinstance(schema, dict) and "$schema" in schema:
                require(isinstance(schema["$schema"], str), f"Invalid JSON Schema dialect for {key}")
                validator = validator_for(schema, default=None)
            else:
                validator = validator_for(schema)
            require(validator is not None, f"Unknown JSON Schema dialect for {key}")
            try:
                validator.check_schema(schema)
            except SchemaError as error:
                raise ValueError(f"Invalid schema for {key}: {error.message}") from error
            # Evaluate supplied schemas locally. The CLI does not fetch external files or URLs.
            check["_validator"] = validator(schema, registry=Registry())
        prepared.append(check)
    require({c["dimension"] for c in checks} == set(DIMENSIONS), "All four dimensions must have checks")
    return prepared


def evaluate(check, candidate, mode):
    case = check["case"]
    output = candidate["prompt"] if mode == "precheck" else candidate.get("outputs", {}).get(case)
    if not isinstance(output, str):
        return None, f"Missing raw output for {case}"
    rule = check["rule"]
    if rule == "rubric":
        judgment = candidate.get("judgments", {}).get(check["id"], {})
        if not isinstance(judgment, dict):
            return None, "Missing anchored judgment or evidence"
        score, evidence = judgment.get("score"), judgment.get("evidence")
        if not finite_number(score) or score not in (0, 0.5, 1) or not isinstance(evidence, str) or not evidence.strip():
            return None, "Missing anchored judgment or evidence"
        return score, evidence
    if rule == "exact":
        return int(output == check["expected"]), f"Exact-text check on {case}"
    try:
        parsed = strict_json(output)
    except ValueError as error:
        return 0, f"{case}: {error}"
    if rule == "json_equal":
        return int(json_equal(parsed, check["expected"])), f"Reference JSON comparison on {case}"
    if rule == "number_close":
        passed = finite_number(parsed) and abs(parsed - check["expected"]) <= check.get("tolerance", 0)
        return int(passed), f"Absolute-tolerance check on {case}"
    from referencing.exceptions import Unresolvable

    try:
        error = next(check["_validator"].iter_errors(parsed), None)
    except Unresolvable as error:
        raise ValueError(f"Unresolved schema reference in {check['id']}: {error}") from error
    return (1, f"Schema passed on {case}") if error is None else (0, f"{case}: {error.message}")


def selected_id(spec, config, name):
    """Read the pinned candidate before processing evidence, including the legacy nested form."""
    if name in spec and name in config:
        require(spec[name] == config[name], f"Conflicting {name} values")
    label = spec.get(name, config.get(name))
    require(isinstance(label, str) and label.strip(), f"Specify {name} for this phase")
    return label


def route_round(config, rows, phase, mode, incumbent_id):
    """Choose the next action using unrounded scores. Validation receives only its finalist."""
    step, limit = config.get("round", 1), config.get("max_rounds", 3)
    target = config.get("target_score", MIN_TOTAL_SCORE)
    floor = config.get("dimension_floor", MIN_DIMENSION_SCORE)
    require(type(step) is int and type(limit) is int and 1 <= step <= limit, "Invalid round or max_rounds")
    require(all(finite_number(n) and 0 <= n <= 100 for n in (target, floor)), "Invalid score thresholds")
    target = max(MIN_TOTAL_SCORE, target)
    floor = max(MIN_DIMENSION_SCORE, floor)
    protected = config.get("protected_dimensions", ["accuracy"])
    require(isinstance(protected, list) and all(d in DIMENSIONS for d in protected), "Invalid protected dimensions")
    eligible = [row for row in rows if row["status"] == "eligible"]
    incumbent = next((row for row in rows if row["id"] == incumbent_id), None)
    if incumbent and incumbent["status"] == "eligible":
        challengers = [row for row in eligible if row["total"] > incumbent["total"]
                       and all(row["scores"][d] >= incumbent["scores"][d] for d in protected)]
        eligible = challengers + [incumbent]

    # A high aggregate can hide an unacceptable dimension. Prefer the best candidate
    # meeting all thresholds, within the candidates allowed to replace the incumbent.
    passing = next((row for row in eligible
                    if row["total"] >= target and min(row["scores"].values()) >= floor), None)
    winner = passing or next(iter(eligible), None)
    incomplete = next((row for row in rows if row["status"] == "incomplete"), None)
    subject = winner or rows[0]
    if incomplete:
        subject = incomplete
        action, code, reason = "complete_evidence", "missing_evidence", "A potentially eligible candidate lacks evidence"
    elif phase == "validation":
        if passing is None:
            action, code, reason = "review_failure", "validation_failed", "The finalist missed its independent acceptance criteria"
        elif mode == "target_run":
            action, code, reason = "accept", "target_validated", "The finalist passed independent target-model checks"
        else:
            action, code, reason = "report_provisional", "provisional_evidence", "The passing checks used proxy outputs or prompt text"
    elif passing:
        action, code, reason = "validate_finalist", "development_target_met", "Freeze the candidate and run independent checks"
    elif step == limit:
        action, code, reason = "review_failure", "max_rounds", "The development targets were not met within the round limit"
    elif incumbent is not None and winner is incumbent:
        action, code, reason = "review_failure", "no_improvement", "No admissible improvement over the incumbent; development targets were not met"
    else:
        action, code, reason = "revise_and_retest", "development_target_missed", "Revise a failed check and rerun the development suite"

    if action in {"complete_evidence", "review_failure"}:
        winner = None
    return winner, {"action": action, "reason_code": code, "reason": reason, "round": step, "max_rounds": limit,
                    "target_score": target, "dimension_floor": floor, "focus_candidate": subject["id"],
                    "missing_checks": subject["missing"],
                    "failed_checks": [x["check"] for x in subject["observations"]
                                      if x["score"] is not None and x["score"] < 1]}


def rank(spec):
    require(isinstance(spec, dict), "A suite must be a JSON object")
    mode, phase = spec["mode"], spec.get("phase", "initial")
    require(mode in {"target_run", "proxy_run", "precheck"}, "Invalid evidence mode")
    require(phase in {"initial", "comparison", "validation"}, "Invalid phase")
    for field in ("target", "suite"):
        require(isinstance(spec.get(field), str) and spec[field].strip(), f"Missing {field}")
    weights = spec.get("weights", DEFAULT_WEIGHTS)
    require(isinstance(weights, dict) and set(weights) == set(DIMENSIONS)
            and all(finite_number(w) and 0 < w <= 100 for w in weights.values())
            and abs(sum(weights.values()) - 100) < 1e-8, "Four positive weights must sum to 100")
    config = spec.get("optimization", {})
    require(isinstance(config, dict), "optimization must be an object")
    finalist = selected_id(spec, config, "finalist_id") if phase == "validation" else None
    incumbent = selected_id(spec, config, "incumbent_id") if phase == "comparison" else None
    checks = build_checks(spec)
    candidates = spec["variants"]
    full_comparison = spec.get("full_comparison", False)
    require(type(full_comparison) is bool, "full_comparison must be true or false")
    if phase == "initial":
        minimum, maximum = (10, 20) if full_comparison else (3, 6)
    else:
        minimum, maximum = (2, 20) if phase == "comparison" else (1, 20)
    require(isinstance(candidates, list) and minimum <= len(candidates) <= maximum,
            f"{phase} requires {minimum} to {maximum} variants")
    ids, prompts, rows = set(), set(), []
    for candidate in candidates:
        require(isinstance(candidate, dict), "Each variant must be an object")
        label = candidate["id"]
        require(isinstance(label, str) and label.strip() and label not in ids, "Invalid or duplicate candidate ID")
        ids.add(label)
        if finalist is not None and label != finalist:
            continue
        require(all(isinstance(candidate.get(k, {}), dict) for k in ("outputs", "judgments")),
                "outputs and judgments must be objects")
        prompt = candidate["prompt"]
        require(isinstance(prompt, str) and prompt.strip() and prompt.strip() not in prompts, "Empty or duplicate prompt")
        prompts.add(prompt.strip())
        groups = {d: [] for d in DIMENSIONS}
        observations, failed_gates, missing = [], [], []
        for check in checks:
            score, evidence = evaluate(check, candidate, mode)
            groups[check["dimension"]].append(score)
            observations.append({"check": check["id"], "case": check["case"], "score": score, "evidence": evidence})
            if score is None:
                missing.append(check["id"])
            elif check.get("hard") and score < 1:
                failed_gates.append(check["id"])
        scores = {d: None if None in values else 100 * sum(values) / len(values) for d, values in groups.items()}
        total = None if missing else sum(scores[d] * weights[d] / 100 for d in DIMENSIONS)
        status = "disqualified" if failed_gates else "incomplete" if missing else "eligible"
        rows.append({"id": label, "status": status, "scores": scores, "total": total,
                     "missing": missing, "failed_gates": failed_gates, "observations": observations,
                     "_length": len(prompt)})

    def order(row):
        values = (row["total"], row["scores"]["accuracy"], row["scores"]["robustness"])
        descending = tuple(-value if value is not None else math.inf for value in values)
        return ({"eligible": 0, "disqualified": 1, "incomplete": 2}[row["status"]], *descending,
                row["_length"], row["id"])

    if finalist is not None:
        require(finalist in ids, "finalist_id must identify a supplied variant")
    if incumbent is not None:
        require(incumbent in ids, "incumbent_id must identify a supplied variant")
    rows.sort(key=order)
    chosen, decision = route_round(config, rows, phase, mode, incumbent)
    winner = chosen["id"] if chosen else None
    recommended = next((v["prompt"] for v in candidates if v["id"] == winner), None)
    provisional = decision["action"] != "accept"
    for row in rows:
        del row["_length"]
        row["scores"] = {d: round(value, 1) if value is not None else None for d, value in row["scores"].items()}
        row["total"] = round(row["total"], 1) if row["total"] is not None else None
    return {"mode": mode, "phase": phase, "target": spec["target"], "suite": spec["suite"],
            "weights": weights, "winner": winner, "recommended_prompt": recommended, "provisional": provisional,
            "optimization": decision, "ranking": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", help="Input JSON file (default: stdin)")
    args = parser.parse_args()
    try:
        raw = Path(args.file).read_text(encoding="utf-8-sig") if args.file else sys.stdin.buffer.read().decode("utf-8-sig")
        result = rank(strict_json(raw))
    except (ValueError, KeyError, TypeError, OSError, ImportError, OverflowError, RecursionError) as error:
        parser.exit(2, f"Cannot score this suite: {error}\n")
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    sys.stdout.buffer.write((output + "\n").encode("utf-8", errors="backslashreplace"))


if __name__ == "__main__":
    main()
