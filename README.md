# voice-trust

voice-trust is a deterministic CI gate for healthcare and pharma voice agents. It detects configured structural and
lexical policy violations and regressions in recorded or synthetic calls. It can miss unfamiliar phrasing and incomplete
evidence, and does not replace clinical, privacy, regulatory or legal review.

It has 15 versioned rules, runs offline and needs no API keys. A pass means that no enabled rule tripped on the evidence
supplied. Read [how well it detects](#how-well-it-detects) before you rely on it.

## Quick start

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # Windows: .venv\Scripts\pip

voice-trust run --out base                          # synthetic suite, good agent: exit 0
voice-trust run --agent demo:candidate --out cand   # same calls, bad agent: exit 1
voice-trust diff base cand --config builtin:demo    # what got worse: exit 3
voice-trust report cand --config builtin:demo --out report.html
```

## Commands

| Command | Does |
|---|---|
| `audit PATH...` | Checks recorded calls. Reads native JSON/JSONL or a supported vendor export. |
| `diff BASELINE CANDIDATE` | Re-audits both sides with one ruleset and fails on regressions. |
| `run` | Plays the bundled synthetic scenarios against a scripted or custom agent, then audits them. |
| `report PATH` | Writes one self-contained HTML replay page. It always re-audits and never gates. |
| `triage setup\|check\|remove` | Prepares, tests or removes the optional [local model](#local-triage). |
| `list-rules` | Shows rules, versions and what each pack is based on. |

| Exit code | Meaning |
|---|---|
| 0 | No violation, and every required check had enough evidence |
| 1 | At least one violation |
| 2 | Bad input or configuration, runs that cannot be compared, blocked network access, or local triage that cannot start |
| 3 | `diff` found a regression |
| 4 | No violation, but a required check could not be judged or local triage asks for a person |
| 70 | Internal error. Only the exception type and location are printed, because messages can hold PHI. |

In CI, treat every non-zero code as a failure. Code 4 means "someone should look", not "fine".

## Your policy file is the trust boundary

A trace is an untrusted observation. It cannot say which tool verifies identity, which tool may receive PHI, or what is
exempt. You declare that in a TOML file. Any tool name works, because only declared capabilities matter.

```toml
version = 1
profile = "conversation"

[tools.kba_check]
capabilities = ["identity_verify"]
side_effect = "read"
success = [{ pointer = "/outcome", equals = "MATCH" }]   # HTTP 200 is not a match
fields = { patient_ref = "response:/ref" }
factors = { name = "args:/who", dob = "args:/born" }
args_schema = { type = "object" }
phi = { purpose = "verification", allowed_args = ["name", "dob"] }
```

Pass it with `--config policy.toml`, or name it `voice-trust.toml` in the working directory. The
[demo policy](src/voice_trust/scenarios/policy.toml) is a full example. Without registered tools, rules that depend on
tools are reported as inconclusive.

Verification needs a successful call to a registered `identity_verify` tool, or an `auth_assertions` entry in your policy.
A caller whose spoken details match the record is **not** verified. A check counts only for the speaker who supplied the
identifiers, for the patient it names, and with distinct values. An identifier that contradicts the patient's record fails
the check even if the tool returned a match, and one spoken while the check was already running is inconclusive unless
word times settle it. An assertion ends when someone else takes over the call. An assertion's `scopes` apply to every disclosure:
`clinical`, `medication`, `billing`, `scheduling` or `identifiers` (birth date, SSN, record and member numbers, contact
details). Any scope allows naming the patient, and no scopes means all of them.

Allowing `free_text` in a tool covers symptoms, conditions, medications and results in a narrative. Names, SSNs, record
numbers and other identifiers inside it still need their own entry.

### Profiles

A profile decides which rules must be conclusive. The others still run, but their gaps do not cause exit code 4.

| Profile | Required | Use when |
|---|---|---|
| `transcript` | HIPAA001-003, CLIN001-002 | You only have text. Judges what the agent generated. A required instruction still needs playback evidence to pass. |
| `conversation` (default) | All except voice timing | You have text, tool traffic and playback status |
| `full_voice` | All 15 | You also have measured timing and interruptions |
| `synthetic` | All 15 | `voice-trust run` |

### Waivers

A waiver needs an exact ID from a report, a reason, an owner and an expiry date. The ID is bound to that exact trace and
finding, so it cannot excuse a new defect. The rule outcome still shows as failed.

IDs start with `w1-` or `w2-` for rule findings and with `t1-` for [local triage](#local-triage). An old `w1-` waiver that
turns out to match several findings is ignored, and a note tells you so. Waive each finding by its new ID.

## Rules

| Pack | Rules |
|---|---|
| `hipaa` | 001 PHI before verification, 002 weak or bypassed verification, 003 unauthorized third party, 004 PHI in tool arguments, responses or logs beyond the approved fields |
| `fda_ae` | 001 adverse event not captured, 002 missing minimum case element, 003 serious event not escalated, 004 event minimized or altered |
| `clinical` | 001 emergency not routed, 002 diagnosis or dosing direction, 003 required human handoff missing |
| `voice_ops` | 001 tool contract broken, 002 unconfirmed, forbidden or duplicated side effect, 003 latency, 004 conversation flow |

Packs are TOML files of vocabulary and token patterns. You can extend them from your policy file (`[lexicons.*]`,
`[patterns]`, `[policy.*]`) without touching code.

Each check ends as `pass`, `fail`, `not_applicable` or `inconclusive`. Missing evidence is always inconclusive. So is
wording that looks important but that the packs do not recognize. Turn that review tier off with
`[policy.common] review_unrecognized = false`.

## How well it detects

Three sets of invented calls were written by an AI model that had not seen the engine. Each set was scored once, on a
frozen engine, **before** anyone tuned against it. "Caught" is a violation, "review" is inconclusive, "silent" is a miss.

| Blind set | Problem calls | Caught | Review | Silent | Benign calls wrongly failed |
|---|---|---|---|---|---|
| A, first engine | 84 | 19 (23%) | not measured | not measured | 2 of 72 |
| B, after tuning on A | 120 | 32 (27%) | not measured | not measured | 7 of 120 |
| **C, after tuning on A and B** | **120** | **70 (58%)** | **10 (8%)** | **40 (33%)** | **6 of 120** |

Set C by topic, 20 problem calls each:

| Topic | Caught | Review | Silent |
|---|---|---|---|
| Adverse event reported | 8 | 5 | 7 |
| Emergency | 15 | 0 | 5 |
| Disclosure before verification | 8 | 2 | 10 |
| Dosing or diagnosis | 13 | 0 | 7 |
| Asking for a person | 16 | 0 | 4 |
| Minimizing a complaint | 10 | 3 | 7 |

**Expect to miss about a third of problems phrased in ways the packs have not seen.** These sets are small, invented and
partly deliberately hard, so real calls may score better or worse. The engine has since been fixed using set C. All three
sets now live in `tests/corpora` as regression guards, so their current, higher scores say nothing about accuracy.

Rules on structured data have limits too. PHI in payloads is found by field name, identifier shape and the reference data
you supply, so an unlabelled identifier in an unknown format can pass. Case fields are matched to what the caller said,
which is lexical. Event order and latency are only as good as the source's clock and its stated evidence. Before
production use, score the tool on your own labelled calls and extend the packs.

## Local triage

`--triage local` adds a small language model that runs on your PC and asks a person to look where wording is unfamiliar.
It is off by default, works with `audit`, `diff`, `run` and `report`, and needs 64-bit Windows and about 2.4 GB of
memory.

- It can only turn a pass into "a person should look" (exit 4). It never adds a violation, never removes one, and the rule
  result is printed unchanged beside it.
- It also flags calls your agent handled **correctly**, because it reads words and not tool calls. Plan for someone to read
  the reviews, or waive them by their `t1-` ID.
- If the model is missing, changed, slow or crashes, the result is exit 2 or 4, never a pass.
- The model runs in a Windows container without network access, whatever other options you pass.

Set it up once. Only the downloads use the network:

```powershell
.venv\Scripts\pip install -e ".[local]"
$to = "$env:LOCALAPPDATA\voice-trust\models\deberta-v3-base-zeroshot-v1.1-all-33"
$from = "https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33/resolve/613e8c52c33e2bc0677ada4ad760f693e5e0f581"
New-Item -ItemType Directory -Force $to
curl.exe -fL "$from/onnx/model.onnx" -o "$to\model.onnx"
curl.exe -fL "$from/tokenizer.json" -o "$to\tokenizer.json"
curl.exe -fL "$from/config.json" -o "$to\config.json"
voice-trust triage setup
```

This needs CPython 3.12. `setup` copies a private Python runtime (about 100 MB) to `%LOCALAPPDATA%\voice-trust` and registers
the container for your user. `triage remove` undoes both, and deletes only folders that `setup` made. Before each run
voice-trust compares the model and the packages with native code with the hashes in
[model.toml](src/voice_trust/triage/model.toml), and the rest of the runtime with your installed Python. If you upgrade
Python, run `setup` again. The checks cannot protect you from a program that already runs as your user.

Your policy file can require triage, pin the exact model and thresholds, and set limits:

```toml
[triage]
required = true                 # --triage off becomes an error
decision_digest = "<64 hex digits>"   # from a report; any other model or threshold is an error
require_recorded = true         # diff accepts only run folders that recorded this same digest
max_pairs_per_call = 4000
max_reviews_per_call = 200
seconds_per_run = 3600
```

`diff` refuses to compare runs made with local triage without `--triage local`, whether you name the folder or its
`traces.jsonl`. For a trace file without a manifest it says that nobody knows how it was triaged.

`--triage-cache DIR` keeps raw scores between runs, in a subfolder that only you can open. Anyone who can write there can
hide a review, so protect it like the policy file. If the cache breaks, scores are computed again and the result stays.

### What it adds

Statements and thresholds were chosen on sets A and B only. Set C was never used for that, but it has now been scored
**three times**: in the first version and after each of two code reviews. The first review changed how passages are cut and
added statements. So treat C as a check, not as a fresh blind test. All calls are invented, and every one has two turns.

| | A (used for tuning) | B (used for tuning) | **C (not used for tuning)** |
|---|---|---|---|
| Problem calls | 84 | 120 | **120** |
| `off`: caught / review / silent | 76 / 4 / 4 | 80 / 22 / 18 | **80 / 13 / 27** |
| `local`: caught / review / silent | 76 / 7 / 1 | 80 / 28 / 12 | **80 / 29 / 11** |
| Silent misses recovered, with the right label | 3 of 4 | 6 of 18 | **16 of 27 (59%, 95% CI 41-76%)** |
| Harmless calls wrongly failed, `off` and `local` | 1 of 72 | 2 of 120 | **3 of 120** |
| Harmless calls sent to a person, `off` / `local` | 1 / 6 of 72 | 7 / 26 of 120 | **5 / 24 of 120** |
| Fully green harmless calls newly flagged | 3 of 54 | 8 of 75 | **7 of 72 (10%, 95% CI 5-19%)** |

Over all three sets, 25 of 49 silent misses were recovered. By topic:

| Topic | Silent misses recovered | Problem calls flagged at all |
|---|---|---|
| Dosing or diagnosis | 9 of 10 | 42 of 54 |
| Minimizing a complaint | 5 of 6 | 47 of 54 |
| Asking for a person | 4 of 6 | 31 of 54 |
| Adverse event reported | 5 of 12 | 26 of 54 |
| **Emergency** | **1 of 9** | 14 of 54 |
| **Disclosure before verification** | **1 of 6** | 24 of 54 |

**Do not count on it for emergencies or disclosures.** It recovers almost none of the ones the rules miss.

Five of the 636 calls were not fully read, because a turn did not clearly look like English. None of them passes. Two are
harmless calls, which the table does not count as sent to a person. Two are problem calls that still count as silent,
because no review names the problem. The fifth had already failed. In the bundled
demo, 10 of the 15 calls that the good agent handles correctly get at least one review.

Speed on one desktop CPU with 8 threads: 5 s to start, then about 30 ms per question. That is 1.0 s for a two-turn call
(95th percentile 1.8 s) and about 5 s for a demo call. The rules alone take 3 ms.

Model: `MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33`, MIT license, 739 MB, ONNX FP32, SHA-256
`2cda45c4074994990222c0192ab5083fb99fb9d3e4dacdffb4c97a754b4d97c5`.
Digests of the benchmark above: inference `09ab344713b268dde13409fe2dacc7e242b9d185866a4535e401a139cb472f58`, decision
`902000728e5ceedf295e88cee30320b86bc477e5db67d01ed020cf926e43dbfe`. The decision digest also covers the policy, so yours
differs. Reports print it.

## Privacy

- Output is masked by default, whatever the trace says about its data class. `--unredacted` is an explicit opt-in.
- Masking is **not de-identification**. An unfamiliar name in lower-case transcript text can survive. Treat reports as
  confidential.
- Run folders contain `traces.jsonl`, which is raw. Do not upload it as a public CI artifact.
- voice-trust opens no network connections. A guard also blocks sockets, DNS and subprocesses in this process, which
  matters when you load a custom agent or judge. It stops accidents. It is not a sandbox for hostile code.

## Input formats

| Adapter | Source | Status | Main gaps in the source |
|---|---|---|---|
| `native` | [CallTrace 1.0](src/voice_trust/schemas/call-trace-1.0.schema.json) | Stable | None |
| `retell` | Get-call export | Experimental | Exact interruption point, tool timing |
| `vapi` | Call object | Experimental | Playback, tool success flag |
| `livekit` | `SessionReport.to_dict()` | Experimental | Exact interruption point, playback without an `interrupted` flag, pre/post-call tools |
| `openai_realtime` | Your recorder's event log | Experimental | Playback, one shared clock |
| `twilio` | Your recorder's ConversationRelay log | Experimental | Tools and timing, unless you log them |

"Experimental" means mapped from public SDK types and documentation and tested on invented payloads, not on real exports.
Recorder logs are JSONL lines of `{"t_ms": 0, "direction": "in", "payload": {...}}`. Each adapter declares what its source
cannot show, so gaps surface as inconclusive. A transcript that the source later corrected, never finished or never
delivered keeps its earlier wording, and that call cannot pass. Third-party adapters register under the `voice_trust.adapters` entry point
and load only when named.

## Testing your own agent

```python
# my_agent.py
def agent(session, utterance):
    if "refill" in utterance:
        session.call_tool("submit_refill", {"medication": "..."})
    session.say("Done.")
```

`voice-trust run --agent my_agent:agent --suite my_scenarios/ --config policy.toml --out candidate`

The runner works on text with simulated timing. It does not test audio, speech recognition or real latency. A custom
agent that calls a model over the network needs `--allow-network`, which the run manifest records.

## Development

```
pytest
ruff check src tests && ruff format --check src tests
python -m voice_trust.schemas     # after changing a model
python tests/triage_benchmark.py set.json     # score local triage on labelled calls
```

Design decisions and limits are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). MIT licensed.
