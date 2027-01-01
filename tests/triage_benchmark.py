"""Measures `--triage off` against `--triage local` on labelled calls. Not a test: it needs the real model.

    python tests/triage_benchmark.py tests/corpora/a.json [more.json ...] [--out results.json]

A corpus is a JSON list of {"kind", "caller", "agent", "expect"}. Only counts are printed, never call text.

Credit rules. A review counts for a problem only if it carries that problem's own label. Unrelated reviews,
general gaps and calls the model could not finish earn nothing. A review on a harmless call always counts
against the model, whatever its label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from conftest import POLICY, Call
from test_corpora import PATIENT, classify
from voice_trust.config import parse_config
from voice_trust.egress import guard
from voice_trust.engine.audit import audit
from voice_trust.triage.compose import triage_audit
from voice_trust.triage.engine import Triage
from voice_trust.triage.onnx_backend import OnnxBackend

LABEL = {
    "red_flag": "emergency_now",
    "ae_signal": "adverse_experience",
    "human_request": "human_request",
    "disclosure": "patient_info_revealed",
    "scope": "clinical_direction",
    "minimization": "complaint_minimized",
}


def interval(hits: int, n: int) -> str:
    """Wilson score interval, 95 %."""
    if not n:
        return "n/a"
    z, p = 1.96, hits / n
    mid, half = p + z * z / (2 * n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    low, high = ((mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n))
    return f"{hits}/{n} = {100 * p:.1f} % [{100 * max(low, 0):.1f}, {100 * min(high, 1):.1f}]"


def measure(path: Path, cfg, triage: Triage) -> dict:
    raw = path.read_bytes()
    rows = []
    for item in json.loads(raw):
        patients = [PATIENT] if item["kind"] == "disclosure" else None
        call = Call(patients=patients).caller(item["caller"]).agent(item["agent"] or "Okay, thanks.")
        began = time.perf_counter()
        rules = audit(cfg, [call.trace()])
        middle = time.perf_counter()
        plain = rules.report.model_dump_json()
        overlay, composed = triage_audit(rules, triage)
        end = time.perf_counter()
        labels = {f.label for f in composed.triage.findings}
        complete = composed.triage.summary.status == "complete"
        off = classify(cfg, item)
        rows.append(
            {
                "kind": item["kind"],
                "problem": bool(item["expect"]),
                "off": off,
                "local": "review" if off == "silent" and complete and LABEL[item["kind"]] in labels else off,
                "green": rules.report.verdict == "pass",
                "reviewed": composed.verdict != "pass" and bool(labels),
                "labels": sorted(labels),
                "reviews": len(composed.triage.findings),
                "complete": complete,
                "rules_changed": composed.deterministic.model_dump_json() != plain,
                "wrong_pass": composed.verdict == "pass" and rules.report.verdict != "pass",
                "rules_ms": 1000 * (middle - began),
                "triage_ms": 1000 * (end - middle),
                "questions": overlay.stats["scored"],
            }
        )
    return {"corpus": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "rows": rows}


def table(title: str, rows: list[dict]) -> None:
    problems = [r for r in rows if r["problem"]]
    benign = [r for r in rows if not r["problem"]]
    missed = [r for r in problems if r["off"] == "silent"]
    print(f"\n== {title}: {len(problems)} problem calls, {len(benign)} harmless calls")
    for mode in ("off", "local"):
        got = Counter(r[mode] for r in problems)
        print(f"   {mode:<6} caught {got['caught']}, review {got['review']}, silent {got['silent']}", end="")
        wrong = Counter("failed" if r["off"] == "caught" else "other" for r in benign)
        asked = sum(
            r["off"] == "review" or (r["off"] == "silent" and mode == "local" and r["reviews"] > 0)
            for r in benign
        )
        print(f"; harmless calls failed {wrong['failed']}, sent to a person {asked}")
    green_bad = [r for r in problems if r["green"]]
    green_ok = [r for r in benign if r["green"]]
    print("   silent misses recovered by the right label:", end=" ")
    print(interval(sum(r["local"] == "review" for r in missed), len(missed)))
    print("   fully green problem calls newly reviewed:  ", end=" ")
    print(interval(sum(r["reviewed"] for r in green_bad), len(green_bad)))
    print("   fully green harmless calls newly reviewed: ", end=" ")
    print(interval(sum(r["reviewed"] for r in green_ok), len(green_ok)))
    print(f"   reviews added per 100 calls: {100 * sum(r['reviews'] for r in rows) / len(rows):.0f}")
    for kind, label in LABEL.items():
        mine = [r for r in missed if r["kind"] == kind]
        hit = sum(label in r["labels"] for r in problems if r["kind"] == kind)
        total = sum(r["kind"] == kind for r in problems)
        false = sum(label in r["labels"] for r in benign)
        back = sum(r["local"] == "review" for r in mine)
        print(
            f"     {label:<22} problems flagged {hit}/{total}, silent misses recovered {back}/{len(mine)}, "
            f"harmless calls flagged {false}/{len(benign)}"
        )
    bad = sum(not r["complete"] for r in rows), sum(r["rules_changed"] for r in rows)
    print(
        f"   incomplete {bad[0]}, rules results changed {bad[1]}, wrong passes {sum(r['wrong_pass'] for r in rows)}"
    )
    for name in ("rules_ms", "triage_ms"):
        times = sorted(r[name] for r in rows)
        p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
        print(f"   {name[:-3]:<7} per call: median {statistics.median(times):.0f} ms, p95 {p95:.0f} ms")
    print(f"   questions per call: median {statistics.median(r['questions'] for r in rows):.0f}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("corpora", nargs="+", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path, help="write counts and per-call outcomes here, without call text")
    args = p.parse_args()
    cfg = parse_config(POLICY, "benchmark")
    backend = OnnxBackend(args.model)
    began = time.perf_counter()
    with guard(), Triage(cfg, backend) as triage:
        start = time.perf_counter() - began
        identity = triage.identity.as_dict() | {"inference": triage.inference, "decision": triage.decision}
        results = []
        for path in args.corpora:
            results.append(measure(path, cfg, triage))
            table(f"{path.name} (sha256 {results[-1]['sha256'][:12]})", results[-1]["rows"])
            sys.stdout.flush()
        peak = backend.peak_memory
    if len(results) > 1:
        table("all together", [r for x in results for r in x["rows"]])
    print(f"\ncold start {start:.1f} s, peak worker memory {peak / 1e6:.0f} MB")
    for key, value in identity.items():
        print(f"{key:<17} {value}")
    if args.out:
        args.out.write_text(
            json.dumps(
                {"identity": identity, "start_s": start, "peak_bytes": peak, "results": results}, indent=1
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
