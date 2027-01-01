"""Command line. Exit codes: 0 ok, 1 violation, 2 bad input or config, 3 regression, 4 inconclusive, 70 internal."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from voice_trust import __version__, canonical
from voice_trust.canonical import one_line
from voice_trust.config import PROFILES, Config, load_config
from voice_trust.egress import guard
from voice_trust.errors import ConfigError, IncomparableError, VoiceTrustError

OK, VIOLATION, USAGE, REGRESSION, INCONCLUSIVE, INTERNAL = 0, 1, 2, 3, 4, 70
_AUDIT_EXIT = {"pass": OK, "fail": VIOLATION, "inconclusive": INCONCLUSIVE}
_DIFF_EXIT = {"pass": OK, "regression": REGRESSION, "inconclusive": INCONCLUSIVE}


def _print(text: str = "") -> None:
    """Write UTF-8 with LF regardless of the console code page."""
    out = getattr(sys.stdout, "buffer", None)
    if out is None:
        sys.stdout.write(text + "\n")
        return
    sys.stdout.flush()
    out.write((text + "\n").encode("utf-8", "replace"))
    out.flush()


def _note(text: str) -> None:
    print(one_line(text), file=sys.stderr)


def _lines(lines: Sequence[str]) -> str:
    """Trace text can reach a terminal or a CI log, so each entry stays one line without control characters."""
    return "\n".join(one_line(x) for x in lines)


def _config(args: argparse.Namespace, default: str | None = None) -> Config:
    path = args.config or default
    if path is None and Path("voice-trust.toml").is_file():
        path = "voice-trust.toml"
        _note("Using ./voice-trust.toml as trusted configuration.")
    cfg = load_config(path, args.profile)
    if not cfg.tools:
        _note("No tools are registered, so rules that depend on tools will be inconclusive. See --config.")
    return cfg


def _backend(args: argparse.Namespace) -> Any:
    from voice_trust.triage.onnx_backend import OnnxBackend

    return OnnxBackend(Path(args.triage_model) if args.triage_model else None)


@contextmanager
def _triage(args: argparse.Namespace, cfg: Config) -> Iterator[Any]:
    """An open model for the whole command, or None. Asked for and unavailable is an error, never a skip."""
    wanted = cfg.user.triage
    if args.triage == "off":
        if args.triage_model or args.triage_cache:
            raise ConfigError("--triage-model and --triage-cache need --triage local")
        if wanted.required or (wanted.require_recorded and args.command == "diff"):
            raise ConfigError("this configuration requires --triage local")
        yield None
        return
    from voice_trust.triage.cache import ScoreCache
    from voice_trust.triage.engine import Triage

    with guard():  # always, even with --allow-network: that flag is for agents and judges
        triage = Triage(
            cfg, _backend(args), ScoreCache(Path(args.triage_cache)) if args.triage_cache else None
        )
    with triage:
        if wanted.decision_digest and wanted.decision_digest != triage.decision:
            raise ConfigError(f"the configuration pins another triage decision digest than {triage.decision}")
        yield triage


def _overlay(audit: Any, triage: Any) -> tuple[Any, Any]:
    """(overlay, composed report), or (None, None) without triage."""
    if audit.ambiguous_waivers:
        _note(f"{len(audit.ambiguous_waivers)} old waiver IDs match several findings and were ignored.")
    if triage is None:
        return None, None
    from voice_trust.triage.compose import triage_audit

    overlay, composed = triage_audit(audit, triage)
    _timing(overlay)
    return overlay, composed


def _timing(*overlays: Any) -> None:
    total = {k: sum(o.stats[k] for o in overlays) for k in ("scored", "cached", "seconds")}
    _note(
        f"Local triage: {total['scored']} questions scored in {total['seconds']:.1f} s, {total['cached']} from cache."
    )
    if any(o.stats["unsaved"] for o in overlays):
        _note("The triage cache could not be written. The results are complete and unaffected.")


def _triage_text(composed: Any, body: str) -> str:
    t, d = composed.triage, composed.deterministic
    s = t.summary
    lines = [
        f"{composed.verdict.upper()}  with local triage: {s.reviews} reviews, {s.gating} need a person, "
        f"{s.waived} waived, {s.incomplete_calls} calls not fully read"
    ]
    names = {c.call: c.scenario_id or c.call_id for c in d.calls}
    for f in t.findings:
        tag = "waived" if f.waiver and f.waiver.status == "active" else "review"
        at = f"{f.anchor.at_ms} ms" if f.anchor.at_ms is not None else f"event {f.anchor.seq}"
        lines.append(f"  {tag:<8}{f.rule_id:<9} {names[f.call]} @ {at}: {f.message} [{f.label} {f.score}]")
    lines += [
        f"  not read {names[c.call]}: {', '.join(c.gaps)}"
        + (f" ({c.omitted_reviews} more reviews)" if c.omitted_reviews else "")
        for c in t.coverage
        if c.status == "incomplete"
    ]
    lines += [_triage_model(t.provenance), composed.disclaimer, "", "Deterministic result:"]
    return _lines(lines) + "\n" + body


def _triage_model(p: Any) -> str:
    return f"Model {p.model} sha256 {p.model_sha256[:16]}, decision {p.decision_digest[:16]}"


def _emit(args: argparse.Namespace, payload: Any, text: str) -> None:
    body = canonical.pretty(payload)
    if args.out:
        canonical.write_atomic(Path(args.out), body)
    _print(body.rstrip("\n") if args.format == "json" else text)


def _audit_text(report: Any) -> str:
    s = report.summary
    lines = [
        f"{report.verdict.upper()}  {s.calls} calls, {s.errors} errors, {s.warnings} warnings, {s.waived} waived"
    ]
    names = {c.call: c.scenario_id or c.call_id for c in report.calls} | {"run": "whole run"}
    for f in report.findings:
        if f.waiver and f.waiver.status == "active":
            tag = "waived"
        else:
            tag = f.severity
        at = f"{f.anchor.at_ms} ms" if f.anchor.at_ms is not None else f"event {f.anchor.seq}"
        lines.append(f"  {tag:<8}{f.rule_id:<9} {names[f.call]} @ {at}: {f.message} [{f.check}]")
    gaps: dict[tuple[str, str], int] = {}
    for call in report.calls:
        for o in call.obligations:
            if o.outcome == "inconclusive":
                level = "required" if o.required else "optional"
                key = (level, f"{o.rule_id} needs {', '.join(o.missing_evidence)}")
                gaps[key] = gaps.get(key, 0) + 1
    for o in report.run_obligations:
        if o.outcome == "inconclusive":
            gaps[
                "required" if o.required else "optional", f"{o.rule_id} needs {', '.join(o.missing_evidence)}"
            ] = 1
    if gaps:
        lines.append("Not judged:")
        lines += [f"  {level:<9} {text} ({n}x)" for (level, text), n in sorted(gaps.items(), reverse=True)]
    m = report.latency
    if m.samples:
        kind = "simulated" if m.simulated else "measured"
        lines.append(
            f"Latency ({kind}): p95 {m.p95_ms} ms, max {m.max_ms} ms, {m.samples} responses in {m.calls} calls"
        )
    for a in report.advisories:
        lines.append(f"  advisory {a.judge} on {a.call}: {a.note}")
    if report.ruleset.disabled_rules:
        lines.append(f"Disabled rules: {', '.join(report.ruleset.disabled_rules)}")
    lines.append(f"Profile {report.profile}, ruleset {report.ruleset.digest[:16]}")
    return _lines(lines)


def cmd_audit(args: argparse.Namespace) -> int:
    from voice_trust.adapters.loader import load
    from voice_trust.engine.audit import audit

    cfg = _config(args)
    with _triage(args, cfg) as triage:
        with guard(not args.allow_network):
            traces, inputs = load(args.paths, args.adapter)
            notes = []
            if args.judge:
                from voice_trust.judge import load_object, run_judge

                notes = run_judge(load_object(args.judge), cfg, traces)
            result = audit(
                cfg,
                traces,
                inputs=inputs,
                as_of=args.as_of,
                strict=args.strict,
                masked=not args.unredacted,
                advisories=notes,
            )
        _, composed = _overlay(result, triage)
    final, text = result.report, _audit_text(result.report)
    if composed:
        final, text = composed, _triage_text(composed, text)
    _emit(args, final.model_dump(mode="json"), text)
    return _AUDIT_EXIT[final.verdict]


def cmd_diff(args: argparse.Namespace) -> int:
    from voice_trust.adapters.loader import load
    from voice_trust.diffing import Thresholds, diff
    from voice_trust.triage import provenance

    cfg = _config(args)
    composed = None
    with _triage(args, cfg) as triage:
        with guard():
            sides = {"baseline": args.baseline, "candidate": args.candidate}
            (base, old_files), (cand, new_files) = (load([p], args.adapter) for p in sides.values())
            was = {
                k: provenance.recorded(p, files)
                for (k, p), files in zip(sides.items(), (old_files, new_files), strict=True)
            }
            limits = Thresholds(args.max_p95_pct, args.p95_floor_ms, args.max_p95_ms)
            report, old, new = diff(cfg, base, cand, limits, as_of=args.as_of, strict=args.strict)
        history, problem = provenance.compare(
            was, triage.decision if triage else None, cfg.user.triage.require_recorded
        )
        # A proven regression outranks a comparison that cannot be trusted to show there is none.
        if problem and report.verdict != "regression":
            raise IncomparableError(problem)
        if triage:
            from voice_trust.triage.compose import triage_diff

            before, after, composed = triage_diff(report, old, new, triage)
            _timing(before, after)
            merged = composed.triage.model_copy(update={"changes": [*history, *composed.triage.changes]})
            composed = composed.model_copy(update={"triage": merged})
        elif history:
            report = report.model_copy(update={"notices": [*report.notices, *history]})
    lines = [
        f"{report.verdict.upper()}  {len(report.regressions)} regressions, {len(report.improvements)} improvements, "
        f"{len(report.unchanged_failures)} unchanged failures"
    ]
    for title, changes in (
        ("Regressions", report.regressions),
        ("Improvements", report.improvements),
        ("Unchanged failures", report.unchanged_failures),
        ("Notices", report.notices),
    ):
        if changes:
            lines.append(f"{title}:")
            lines += [
                f"  {c.kind:<20} {c.scenario_id or 'whole run'}: {c.detail}{f' [{c.rule_id}]' if c.rule_id else ''}"
                for c in changes
            ]
    x = report.latency
    kind = "simulated" if x["simulated"] else "measured"
    lines.append(
        f"p95 latency ({kind}): {x['baseline_p95_ms']} -> {x['candidate_p95_ms']} ms, {x['status'].replace('_', ' ')}"
    )
    lines.append(f"Profile {report.profile}, ruleset {report.ruleset_digest[:16]}")
    if composed is None:
        _emit(args, report.model_dump(mode="json"), _lines(lines))
        return _DIFF_EXIT[report.verdict]
    t = composed.triage
    top = [
        f"{composed.verdict.upper()}  with local triage: {t.candidate.gating} candidate reviews need a person, "
        f"{t.status.replace('_', ' ')}"
    ]
    top += [f"  {c.kind:<24} {c.scenario_id or 'whole run'}: {c.detail}" for c in t.changes]
    top += [_triage_model(t.provenance), "", "Deterministic result:"]
    _emit(args, composed.model_dump(mode="json"), _lines([*top, *lines]))
    return _DIFF_EXIT[composed.verdict]


def cmd_run(args: argparse.Namespace) -> int:
    from voice_trust.adapters.loader import dump_jsonl
    from voice_trust.engine.audit import audit
    from voice_trust.report.render import render
    from voice_trust.scenarios.runner import load_suite, manifest, run_suite
    from voice_trust.triage import provenance

    cfg = _config(args, None if args.suite else "builtin:demo")
    suite = load_suite(args.suite)
    if args.repeat < 1:
        raise VoiceTrustError("--repeat must be at least 1")
    with _triage(args, cfg) as triage:
        with guard(not args.allow_network):
            tracks = {"demo:baseline": "baseline", "demo:candidate": "candidate"}
            if args.agent in tracks:
                agent: Any = tracks[args.agent]
            else:
                from voice_trust.judge import load_object

                agent = load_object(args.agent)
                if not callable(agent):
                    raise VoiceTrustError("the agent must be callable as agent(session, utterance)")
            traces = run_suite(suite, agent, args.repeat, args.agent)
            result = audit(cfg, traces, as_of=args.as_of, strict=args.strict)
        _, composed = _overlay(result, triage)
    final, text = result.report, _audit_text(result.report)
    if composed:
        final, text = composed, _triage_text(composed, text)
    if args.out:
        out, lines = Path(args.out), dump_jsonl(traces)
        canonical.write_atomic(out / "traces.jsonl", lines)
        about = manifest(
            suite,
            args.agent,
            args.repeat,
            args.allow_network,
            provenance.text_digest(lines),
            provenance.block(composed.triage if composed else None),
        )
        canonical.write_atomic(out / "manifest.json", canonical.pretty(about))
        canonical.write_atomic(out / "audit.json", canonical.pretty(final.model_dump(mode="json")))
        canonical.write_atomic(out / "report.html", render(result, composed))
        _note(f"Wrote traces.jsonl, manifest.json, audit.json and report.html to {out}")
    if args.format == "json":
        _print(canonical.pretty(final.model_dump(mode="json")).rstrip("\n"))
    else:
        _print(text)
    return _AUDIT_EXIT[final.verdict]


def cmd_report(args: argparse.Namespace) -> int:
    """Always re-audits the traces, so a report can never show stale results."""
    from voice_trust.adapters.loader import load
    from voice_trust.engine.audit import audit
    from voice_trust.report.render import render

    cfg = _config(args)
    with _triage(args, cfg) as triage:
        with guard():
            traces, inputs = load([args.path], args.adapter)
            result = audit(
                cfg, traces, inputs=inputs, as_of=args.as_of, strict=args.strict, masked=not args.unredacted
            )
        _, composed = _overlay(result, triage)
    page = render(result, composed)
    canonical.write_atomic(Path(args.out), page)
    verdict = (composed or result.report).verdict
    _print(f"Wrote {args.out} (audit verdict: {verdict}; this command reports, it does not gate)")
    return OK


def cmd_triage(args: argparse.Namespace) -> int:
    """Prepare, test or remove the isolated model runtime. None of these touch the network."""
    from voice_trust.triage import runtime

    if args.action == "remove":
        left = runtime.remove_runtime()
        for path in left:
            _note(f"Left alone, because voice-trust did not make it: {path}")
        _print(f"Removed the isolated runtime. Model files stay in {runtime.home() / 'models'}.")
        return OK
    if args.action == "setup":
        folder = runtime.install_runtime()
        _print(f"Isolated runtime ready in {folder}")
    from voice_trust.triage.diagnose import diagnose

    with guard():
        lines, healthy = diagnose(_backend(args))
    _print(_lines(lines))
    return OK if healthy else USAGE


def cmd_list_rules(args: argparse.Namespace) -> int:
    cfg = _config(args) if args.config or args.profile else load_config(None)
    packs = sorted(set(cfg.rule_pack.values()))
    if args.pack and args.pack not in packs:
        raise VoiceTrustError(f"unknown pack; choose from {', '.join(packs)}")
    rows = [
        {
            "id": r,
            "version": m.version,
            "pack": cfg.rule_pack[r],
            "pack_version": cfg.pack_versions[cfg.rule_pack[r]],
            "severity": cfg.severity(r),
            "enabled": cfg.enabled(r),
            "required": r in cfg.profile.required,
            "title": m.title,
        }
        for r, m in cfg.rules.items()
        if args.pack in (None, cfg.rule_pack[r])
    ]
    basis = {p: cfg.pack_info[p].get("basis", "") for p in packs if args.pack in (None, p)}
    if args.format == "json":
        _print(
            canonical.pretty(
                {"rules": rows, "basis": basis, "profile": cfg.profile.name, "ruleset": cfg.ruleset_digest}
            ).rstrip()
        )
        return OK
    lines = []
    for pack, text in sorted(basis.items(), key=lambda p: [r["pack"] for r in rows].index(p[0])):
        lines.append(f"{pack} {cfg.pack_versions[pack]}: {cfg.pack_info[pack].get('title', '')}")
        lines += [
            f"  {r['id']:<9} v{r['version']}  {r['severity']:<8}{r['title']}{'' if r['enabled'] else ' (disabled)'}"
            for r in rows
            if r["pack"] == pack
        ]
        lines.append(f"  Basis: {text}")
    _print(_lines(lines))
    return OK


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="voice-trust",
        description="Deterministic, offline compliance and regression gate for healthcare voice agents.",
        epilog="Exit codes: 0 ok, 1 violation, 2 bad input or config, 3 regression, 4 inconclusive, 70 internal error.",
    )
    p.add_argument("--version", action="version", version=f"voice-trust {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(s: argparse.ArgumentParser, evaluates: bool = True) -> None:
        s.add_argument("--config", help="trusted policy TOML, or builtin:demo")
        s.add_argument("--profile", choices=sorted(PROFILES), help="override the profile in the config")
        if evaluates:
            s.add_argument("--strict", action="store_true", help="warnings also gate")
            s.add_argument(
                "--as-of", metavar="DATE", help="evaluation date for waiver expiry (recorded in the report)"
            )

    def triage(s: argparse.ArgumentParser) -> None:
        s.add_argument(
            "--triage",
            choices=("off", "local"),
            default="off",
            help="local: also let an offline model ask for a person where wording is unfamiliar (slower)",
        )
        s.add_argument("--triage-model", metavar="DIR", help="folder with the reviewed model files")
        s.add_argument("--triage-cache", metavar="DIR", help="keep raw scores here (off by default)")

    def adapter(s: argparse.ArgumentParser) -> None:
        s.add_argument("--adapter", help="input format; detected when omitted")

    def fmt(s: argparse.ArgumentParser) -> None:
        s.add_argument("--format", choices=("text", "json"), default="text")

    a = sub.add_parser("audit", help="check recorded calls against the rule packs")
    a.add_argument("paths", nargs="+", metavar="PATH")
    common(a)
    adapter(a)
    fmt(a)
    a.add_argument("--out", help="also write the JSON report here")
    a.add_argument("--unredacted", action="store_true", help="keep raw identifiers in the JSON report")
    a.add_argument(
        "--judge", metavar="MODULE:OBJECT", help="advisory judge; runs third-party Python, never gates"
    )
    a.add_argument("--allow-network", action="store_true", help="lift the egress guard for the judge")
    triage(a)
    a.set_defaults(run=cmd_audit)

    d = sub.add_parser("diff", help="fail if the candidate regressed from the baseline")
    d.add_argument("baseline")
    d.add_argument("candidate")
    common(d)
    adapter(d)
    fmt(d)
    d.add_argument("--out", help="also write the JSON report here")
    d.add_argument(
        "--max-p95-pct", type=float, default=10.0, help="allowed p95 growth in percent (default 10)"
    )
    d.add_argument("--p95-floor-ms", type=int, default=50, help="ignore growth at or below this (default 50)")
    d.add_argument(
        "--max-p95-ms",
        type=int,
        default=250,
        help="fail on growth above this at any percentage (default 250)",
    )
    triage(d)
    d.set_defaults(run=cmd_diff)

    r = sub.add_parser("run", help="run the synthetic scenario suite offline and audit it")
    r.add_argument("--suite", help="directory of scenario TOML files (default: bundled)")
    r.add_argument(
        "--agent", default="demo:baseline", help="demo:baseline, demo:candidate or module:callable"
    )
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--out", help="directory for traces, manifest, audit and HTML report")
    r.add_argument("--allow-network", action="store_true", help="lift the egress guard for a custom agent")
    common(r)
    fmt(r)
    triage(r)
    r.set_defaults(run=cmd_run)

    h = sub.add_parser("report", help="write a self-contained HTML replay report")
    h.add_argument("path", metavar="RUN_OR_TRACE")
    h.add_argument("--out", default="voice-trust-report.html")
    h.add_argument("--unredacted", action="store_true", help="include raw transcript and tool data")
    common(h)
    adapter(h)
    triage(h)
    h.set_defaults(run=cmd_report)

    t = sub.add_parser("triage", help="prepare or test the isolated local model")
    t.add_argument("action", choices=("setup", "check", "remove"))
    t.add_argument("--triage-model", metavar="DIR", help="folder with the reviewed model files")
    t.set_defaults(run=cmd_triage)

    x = sub.add_parser("list-rules", help="show rules, versions and their basis")
    x.add_argument("--pack")
    common(x, evaluates=False)
    fmt(x)
    x.set_defaults(run=cmd_list_rules)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        return args.run(args)
    except VoiceTrustError as exc:
        _note(f"voice-trust: error: {exc}")
        return USAGE
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        # Python would exit 1 here, which CI would read as a compliance violation. The message may hold PHI.
        frame = exc.__traceback__
        while frame and frame.tb_next:
            frame = frame.tb_next
        where = f"{Path(frame.tb_frame.f_code.co_filename).name}:{frame.tb_lineno}" if frame else "unknown"
        _note(f"voice-trust: internal error: {type(exc).__name__} at {where}")
        return INTERNAL
