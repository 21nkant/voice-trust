# Architecture, v0.2

## Flow

```
vendor export -> adapter -> CallTrace 1.0 (untrusted) -+
                                                       +-> facts -> state machines -> 15 rules -> obligations -> report / diff
policy.toml + rule packs (trusted) --------------------+
```

| Layer | Folder | Job |
|---|---|---|
| Model | `model/` | Strict trace and report documents. Unknown fields are errors. |
| Adapters | `adapters/` | Map a vendor format. Declare what it cannot show. Never judge. |
| Facts | `facts/` | Text analysis: stems, spoken numbers and dates, negation, patterns, PHI matching |
| Engine | `engine/` | Per-call state: order, delivery, identity, disclosures, adverse-event cases, masking |
| Rules | `rules/` | Turn state into obligations and findings |
| Packs | `packs/` | Vocabulary, patterns and thresholds, in TOML |

## Decisions

**Four outcomes, stored per obligation.** Two adverse-event cases in one call are judged separately. Rule and call results
are derived from the worst obligation.

**Order is proven, not assumed.** `CallView.before(a, b)` returns yes, no or unknown. It uses the clock when there is one
shared clock, and sequence numbers when the source is causal. The order in which a log observed events proves nothing,
however many turns lie in between. Unknown becomes inconclusive.

**Delivery is separate from generation.** A leak the caller never heard is a warning. An emergency instruction the caller
never heard is a failure. An interrupted turn with an unknown cut-off is "maybe". `exposure` judges what the agent should
not say and may use generated text in the transcript profile. `delivery` gives credit and always needs playback evidence.

**Verification can be lost.** The latest attempt wins. A speaker change, a handover phrase or a third-party claim resets
it. A check counts only identifiers stated by the current speaker, each value once, and must not name another patient.
Assertion scope applies to every disclosure category. If a call lists several patients and nothing shows which one a
disclosure is about, it passes only if all of them were verified and is otherwise inconclusive.

**A confirmation can be withdrawn.** A "yes" holds until the caller cancels, declines a repeat, changes the request or hands
over the phone. Possible second thoughts are inconclusive.

**Mentions are not relationships.** An adverse-event case needs a person who uses the product, or wording that ties the
event to it. A complaint next to a refill request goes to review. A firm other cause ("from poison ivy") opens no case.

**Payload paths are typed.** An integer step is an array index and may be shown. A string step is an object key and is
masked, even if it is all digits.

**A call needs a conversation.** Without words from both sides, or with an unsettled transcript, text rules cannot pass.

**Unfamiliar wording gets reviewed.** A blind test showed most misses ended as silent passes. The engine now looks for
the *shape* of a problem: a change tied to a medicine, several danger words together, or an answer to a question about a
patient. If it cannot classify what it sees, the result is inconclusive.

**Diff treats silence as suspicious.** Both sides are re-audited with one ruleset. Weaker evidence, fewer caller turns, lost
repetitions, caller turns that lost their reply and rules that stop triggering are regressions. A finding counts as fixed only if its rule now passes or the
agent behaviour that triggered it is gone, with no loss of evidence.

**Latency.** p95 regresses if it grows by more than 50 ms and more than 10%, or by more than 250 ms at any percentage. It is
compared only with at least 20 samples from 5 calls. Falling below that is a regression by itself. Time-to-first-byte is never used as latency.

## Local triage (v0.2)

`--triage local` adds a second opinion for unfamiliar wording. Three results are kept strictly apart:

```
D  deterministic audit      finished first: verdict, findings, IDs, waivers, counts, --strict
T  triage overlay           reviews and gaps from a local model; reads D's calls, cannot write to D
C  composed document 1.1    { verdict, deterministic: D word for word, triage: T }
```

| D | T complete, nothing open | T has an open review | T incomplete |
|---|---|---|---|
| pass (0) | 0 | 4 | 4 |
| fail (1) | 1 | 1 | 1 |
| inconclusive (4) | 4 | 4 | 4 |

An open review is an unwaived one on a rule the profile requires. Reviews on other rules are shown and do not gate.

**Triage can only ask for a person.** `T` has no way to express pass, fail or "ignore". D is frozen as text before the
model starts and C is built from that text. Nothing in a call cancels a review, neither good handling later on nor a
rule finding in the same turn. Automatic discharge was considered and rejected, because every form of it can hide a
second problem. The price is that correctly handled emergencies and adverse events also get reviews.

**The model is a scorer.** It gets a passage and a fixed statement and returns one integer. Passages, offsets, speakers and
messages come from `triage/plan.py` and `triage/labels.toml`. Transcript text cannot instruct it, because it generates
nothing. Every turn of a label's speaker is read in overlapping views, including turns that already have a finding. Text
that was added can raise a flag but not remove one, because each sentence is also read alone.

**Turns are not units of meaning.** Live agents send one answer as several turns, with fillers, tool calls and system
events in between. So every label has statements that need no other speaker, a reply is read after the last thing the
caller said however many agent turns ago that was, and pieces of an unfinished sentence are joined.

**Every review keeps its own place.** Views of the same words in one turn become one review at the narrowest passage.
Reviews in different turns are never merged. Words of an earlier turn that were read along are listed as such, with their
own masked turn ID, and the waiver ID covers every view that supports the review.

**Gaps are never a pass.** A dead, slow or malformed worker, a passage too long for the model, a turn that is not clearly
English or a used-up limit make that call incomplete. That gates in every profile and cannot be waived. Coverage is counted
per label: a sentence that a label applies to must have been scored for that label.

**Limits cover the whole overlay.** Besides questions and seconds there are limits on passages and on reviews, because
repeated words cost the model nothing but would still fill memory and the report. One deadline covers planning, cached
and new scores, grouping and writing. It is checked after each step, whether or not there is a review
to write. When reviews have to be left out, different ones are kept before repeated ones, and the number left out is
reported.

**The cache is only a shortcut.** An entry that cannot be read, or is damaged, oversized or a link, is computed again. If
writing fails, a note says so and the results stay. Entries live in a subfolder that only the current user and the system
can open.

**Isolation comes from Windows, not from Python.** ONNX Runtime is native code, so an audit hook cannot prove it stays
offline. The worker runs in an AppContainer without capabilities, in a job object that limits memory and forbids child
processes. The parent asks the kernel to confirm this before the first instruction runs. The worker gets three handles, three
environment variables and a private copy of Python, which is the only folder it was given. It receives the model as bytes
and checks the hash again. Other systems have no equivalent here yet, so triage refuses to start on them.

**Only the reviewed files run.** `triage/model.toml` pins the model, tokenizer and configuration by SHA-256, and ONNX
Runtime, numpy and tokenizers by a hash over all their files, worked out from the published wheels. At every start the
private Python must contain exactly the expected files: those packages, the worker that ships with voice-trust, and the
standard library of the installed Python. Nothing inside the runtime folder is asked what it should contain. The ONNX graph
is also searched, including subgraphs and functions, for external data and custom operators.

**The checked file is the file that is used.** Paths are followed link by link and never off a local drive. Links inside the
model, runtime and cache folders are refused. Files are hashed, searched and sent through the same open handle, and Windows
lets nobody change them until the worker is ready.

**Setup deletes only what it made.** Every runtime carries a marker with its own name. `triage setup` and `triage remove`
delete a folder only if it lies directly in the runtime folder, has a runtime's name, holds the matching marker and is not
a link. Anything else is reported and left alone. No part of the path may be a link or junction, and the runtime folder is
held open meanwhile, so that it cannot become one. A new runtime is built in a folder with a random name, and the old one
is moved aside until the new one is in place.

**What has to be trusted.** The Python installation, voice-trust itself and its installed packages, the policy file, the
cache, and the folder `%LOCALAPPDATA%\voice-trust`. A program that runs as the same user can change any of these, and
against that the checks are no protection. It could, for example, add a file to the runtime folder between the check and
the start. What the checks do catch is damage, mix-ups, other builds and a folder that was tampered with earlier.

**Two digests.** The inference digest covers everything that can change a score, and keys the cache. The decision digest
adds thresholds, enabled rules, profile requirements, limits, the code of `triage/` and the ruleset digest. The last one
stands for the vocabulary, tokenizer and language check, which decide what counts as read. Waivers (`t1-`) are bound to
the trace, the passages and the decision digest, so any of these changes needs a new review. `[triage] decision_digest` in
the policy pins it.

**Diff compares like with like.** Both sides are scored by the same open model. Reviews are matched as multisets by
scenario, label, speaker and words, including words read along from an earlier turn. "New" and "gone" are only said if the
other side was read completely for that scenario and label. Otherwise the review is `review_signal_unassessed`. One that is
gone is a notice, never a fix. A proven regression always exits 3.

**How a run was triaged is checked, not assumed.** A run made with local triage cannot be compared with triage off, or with
another decision digest: exit 2. This holds whether the folder or its `traces.jsonl` is named. The manifest must be well
formed for its version and carry the hash of the very text that was audited. Plain trace files have an unknown history,
and the diff says so. The manifest is not signed, so whoever made a run can also write its manifest. Where the history
matters, `[triage] require_recorded` refuses anything without a matching record.

**`w1-` waiver IDs could collide.** Two omitted symptoms in one record shared an ID, so one waiver excused both. Findings
without a text span, or with a shared ID, now get a `w2-` ID that includes the evidence. An old `w1-` waiver still works if
it fits exactly one finding. Otherwise it is ignored and a note says so.

**Egress guard.** It now refuses every socket family except local Unix sockets when the socket is created. That covers name
lookups, IPv4-mapped addresses, proxies and Windows asyncio, whose connect call raises no audit event. Process creation is
refused at the system call. Overlapping guards in threads each keep their own count.

### v0.2 design review

| Finding | Resolution | Tests |
|---|---|---|
| Triage could alter rule results | D, T and C are separate | `test_any_model_output_leaves_the_rules_result_identical`, `test_exit_matrix` |
| Waivers collided and could cross over | `w2-` and `t1-` IDs | `test_waiving_one_omission_leaves_the_other`, `test_the_two_kinds_of_waiver_never_mix` |
| Guard missed DNS, asyncio, proxies, IPv6 | Refused at socket creation | `test_egress.py` |
| Native code could use the network | AppContainer, checked from outside | `test_windows_denies_the_worker_everything_but_its_pipes` |
| Model files could load other files or code | Hashes and a graph search | `test_external_data_is_refused_wherever_it_hides`, `test_custom_operators_are_refused` |
| Discharge or skipping could hide a problem | Neither exists | `test_good_handling_does_not_cancel_a_review`, `test_a_finding_on_a_turn_does_not_cover_the_rest_of_the_turn` |
| A failing model could look like a pass | Non-waivable gap | `test_malformed_scores_are_never_a_pass`, `test_incomplete_triage_gates_in_every_profile_and_cannot_be_waived` |
| Damaged or stale cache | Strict check, then recompute | `test_damaged_cache_entries_are_recomputed`, `test_cache_is_reused_only_for_the_same_question` |
| Quiet downgrade in `diff` | Recorded in the run manifest | `test_run_folders_remember_how_they_were_triaged`, `test_a_downgrade_never_hides_a_proven_regression` |
| Statements could quote test calls | Word overlap is tested | `test_triage_leakage.py` |

### v0.2 code review

| Finding | Resolution | Tests |
|---|---|---|
| A filler turn before the answer hid it | Answers are read alone and after the caller's last words, across turns | `test_splitting_a_reply_keeps_its_review`, `test_a_sentence_streamed_in_pieces_is_read_whole`, and with the real model `test_the_real_model_reads_a_reply_however_it_is_split` |
| A label nobody asked about counted as covered | Coverage per label | `test_a_label_that_could_not_be_asked_is_not_covered` |
| A cache error lost the audit | Read again or carry on, with a note | `test_a_broken_cache_costs_time_and_nothing_else`, `test_a_crash_anywhere_in_triage_keeps_the_rules_result` |
| `diff run/traces.jsonl` skipped the manifest | Same check for the file as for the folder, strict manifests | `test_naming_the_traces_file_does_not_hide_how_a_run_was_triaged`, `test_old_and_edited_manifests`, `test_the_manifest_is_bound_to_the_traces_that_were_read`, `test_a_policy_can_demand_recorded_triage` |
| Merging reviews lost where they were | Reverted. Each passage has its own turn ID and waiver | `test_two_passages_that_need_a_person_are_never_folded_into_one`, `test_a_waiver_covers_exactly_the_views_that_supported_it` |
| The runtime vouched for itself | Compared with hashes from outside the folder | `test_a_runtime_cannot_vouch_for_itself`, `test_native_code_must_be_the_reviewed_build_even_if_it_was_installed`, `test_the_installed_packages_are_the_published_ones` |
| Links could lead to a file server | Followed without opening, refused inside trusted folders | `test_a_link_to_a_server_is_read_but_never_followed`, `test_the_files_that_were_checked_are_the_files_that_are_read`, `test_only_this_user_can_open_the_cache` |
| Checking one of two patients covered both | With several possible patients, all must be verified or the result is inconclusive | `test_checking_one_patient_does_not_cover_an_unknown_subject`, `test_an_established_subject_is_judged_as_before` |
| Short foreign sentences passed | Each turn is clearly English, clearly not, or unsure. Only the first counts as read | `test_language.py`, `test_a_short_turn_in_another_language_is_a_gap` |
| Word lists were missing from the decision digest | The ruleset digest is part of it | `test_the_decision_digest_covers_everything_that_decides_what_is_read`, `test_changing_a_word_list_or_the_tokenizer_changes_the_digests` |
| Repetition multiplied the work and the report | Limits on passages and reviews, one deadline, indexed grouping | `test_repeated_words_cannot_multiply_the_report`, `test_grouping_does_not_grow_with_the_square_of_the_call`, `test_time_covers_planning_and_writing_not_only_the_model` |
| An unread candidate looked like a fix | `review_signal_unassessed` | `test_gone_needs_a_candidate_that_was_read`, `test_new_needs_a_baseline_that_was_read`, `test_the_same_short_answer_to_another_question_is_another_review` |

A final check found four more.

| Finding | Resolution | Tests |
|---|---|---|
| Setup followed a junction and could delete an unrelated folder | No links in the path, a marker for our own folders, random staging names | `test_triage_setup.py`, above all `test_a_link_above_the_runtime_stops_everything` and `test_setup_refuses_a_folder_it_did_not_make` |
| "NO PUEDO RESPIRAR." passed, because capitals meant names | Capital letters play no part. Names count only if they are on record | `test_capital_letters_change_nothing`, `test_patient_names_are_english_enough_in_any_case` |
| The deadline was not checked when there was nothing to write | Checked after every step | `test_work_past_the_deadline_is_never_complete`, `test_a_backend_that_ignores_its_own_limit_is_not_complete` |
| A list in the manifest crashed `diff` | Refused like any other malformed manifest, exit 2 | `test_old_and_edited_manifests` |

### Scoring a new blind set

1. Do not change `labels.toml`, `plan.py` or the packs after seeing the set. Note `voice-trust triage check`'s digests.
2. Run `python tests/triage_benchmark.py set.json --out result.json` once.
3. Publish that first result, whatever it is. After any tuning the set is a development set.

## Review findings and how they were resolved

| Finding | Resolution | Tests |
|---|---|---|
| Traces could grant trust | Capabilities, PHI policy, side effects and waivers exist only in the policy file. Trace-embedded tool specs are compared, never used. | `test_trace_cannot_smuggle_in_trust`, `test_trace_cannot_grant_itself_permissions` |
| `spoken_text ?? text` hid playback | `Playback` status with an optional heard prefix. "Unknown" differs from "nothing". | `test_interrupted_before_the_diagnosis_was_heard` |
| Matching context counted as verification | Only a registered tool success or an operator assertion verifies | `test_trusted_upstream_assertion` |
| Ambiguous overlap was judged | Three-valued order, inconclusive when unknown | `test_less_evidence_never_turns_a_problem_into_a_pass` |
| Adverse events were mixed together or dropped | Cases are keyed by affected person. A worsening old condition opens a case. | `test_fda.py` |
| Masking depended on `data_class` | Always masked. `data_class` is informational. | `test_no_identifier_survives_in_json_or_html` |
| Diff could reward lost evidence | Evidence loss is a regression for every channel | `test_losing_any_evidence_channel_is_a_regression` |
| HTML injection | Mask, then escape. No trace data in scripts. CSP with exact hashes. | `test_trace_text_cannot_become_markup`, `test_page_is_self_contained_with_an_exact_csp` |
| Weak fingerprints | Waiver IDs bind to one finding in one trace. The diff key includes the value, held only in memory. | `test_waiver_cannot_transfer_to_another_trace`, `test_same_rule_different_value_is_a_new_leak` |

### Implementation audit

All of these are in `tests/test_audit_findings.py`, each with close variants of the reported case.

| Finding | Resolution | Tests |
|---|---|---|
| Verification authorized the wrong person | Bound to speaker, patient, epoch and distinct values. Scope checked on every disclosure. | `test_identifiers_do_not_carry_over_to_a_new_speaker`, `test_patient_reference_must_match_the_patient_discussed`, `test_one_value_is_one_identifier`, `test_upstream_assertion_scope_applies_to_every_disclosure` |
| "Either" emergency route passed on missing evidence | Three-valued OR | `test_either_route_needs_one_established_pathway` |
| Wrong dose quotes passed | Amount, unit, rate and course are compared as separate parts, for the same patient and product | `test_dose_components_keep_their_roles`, `test_dose_record_must_belong_to_this_patient_and_product` |
| One intake satisfied two patients | Distinct case ID and patient needed. Each element is checked against its own kind of source. | `test_repeated_intake_covers_one_person`, `test_same_case_id_is_one_case`, `test_every_element_needs_its_own_source` |
| Numeric object keys survived masking | Typed paths | `test_numeric_keys_are_masked_everywhere` |
| Free text bypassed PHI limits | Identifiers inside free text are classified as well | `test_free_text_permission_does_not_cover_identifiers` |
| Deleting a reply turned the diff green | Lost replies regress, and a call without a conversation cannot pass | `test_missing_agent_reply_is_a_regression`, `test_a_trace_without_a_conversation_cannot_pass` |
| Withdrawn confirmation still allowed a write | Later caller turns and speaker changes are checked | `test_withdrawn_confirmation_does_not_authorize`, `test_new_speaker_does_not_inherit_the_confirmation` |
| PHI fingerprints were coarse | One finding per occurrence, with its value in memory only | `test_new_leaked_value_is_a_new_regression`, `test_values_never_reach_the_report_and_waivers_stay_distinct` |
| Observed order was treated as causal | Observed order proves nothing | `test_intervening_turns_do_not_prove_order` |
| Unknown playback got credit | Separate `exposure` and `delivery` | `test_transcript_profile_judges_words_but_never_credits_delivery`, `test_livekit_playback_needs_an_explicit_flag` |
| Overfitted phrases | Context required, everyday meanings listed, minimal pairs added | `test_emergency_minimal_pairs`, `test_adverse_event_minimal_pairs`, `test_everyday_meaning_is_not_an_adverse_event` |
| Any symptom plus any product opened a case | A relationship is required | `test_symptom_with_its_own_cause_is_not_a_case`, `test_unexplained_symptom_beside_a_refill_is_reviewed_not_failed` |
| Adapters hid uncertain transcripts | Early, revised, missing and unfinished transcripts are kept and flagged | `test_openai_keeps_a_transcript_that_arrives_before_its_item`, `test_twilio_final_prompt_replaces_a_corrected_partial`, `test_uncertain_transcript_cannot_pass` |
| Lost latency coverage did not gate | Losing enough samples is a regression | `test_losing_enough_samples_gates_by_itself` |
| Control characters reached the terminal | Identifiers and output lines are normalized to one line | `test_trace_text_cannot_control_the_terminal` |

A second review found close variants that still passed. Their tests are in the same file.

| Finding | Resolution | Tests |
|---|---|---|
| Representative assertion outlived its speaker | An assertion covers whoever was on the line at the start. A verified patient's spoken permission covers the next speaker only. | `test_representative_assertion_ends_with_the_speaker`, `test_patient_consent_covers_only_the_next_speaker` |
| Contradicting birth date still verified | One contradicting identifier is a mismatch, whatever the tool returned. Unclear differences, such as another surname, are inconclusive. | `test_contradicting_identifier_does_not_verify`, `test_partly_different_name_is_unresolved` |
| Spoken decimals and mixed fractions were split | One numeric grammar (`facts/numbers.py`) reads an expression whole or marks it unreadable. It also checks confirmed quantities. | `test_numbers_are_read_whole_or_not_at_all`, `test_confirmed_quantity_is_read_whole` |
| Reworded duplicate reports covered two patients | People are compared by name, relation, age, sex and birth date (`engine/people.py`). A second case needs evidence of a second person and its own case number. Escalations follow the same rule. | `test_reworded_patient_is_the_same_patient`, `test_two_records_without_case_ids`, `test_reworded_escalation_covers_one_person` |
| Retry skipped the withdrawal check | Every attempt, including an idempotent replay, needs a confirmation that still stands | `test_retry_after_withdrawal_fails`, `test_retry_for_a_new_speaker_or_after_second_thoughts_is_open` |
| Overlapping identifiers got credit | Unknown order is inconclusive unless word times show the identifier was complete before the check | `test_check_started_while_the_caller_was_still_talking`, `test_word_times_can_settle_the_order` |

A third review found three more. Again the tests are in the same file.

| Finding | Resolution | Tests |
|---|---|---|
| Matching tablet strength hid a different dose | Measures are compared by the total taken at a time, count times strength. If a text allows two readings, as in "2 tablets (5 mg)", the quote is inconclusive. | `test_total_dose_counts_every_tablet` |
| Two descriptions of the caller covered two patients | Any part of the caller's name, or "self", is the caller, and a conflicting age does not change that. A further case also needs evidence for its own person: relation, or a name or age the caller gave. | `test_reporter_does_not_stand_in_for_the_second_patient`, `test_both_people_recorded_passes_in_any_order`, `test_escalations_need_the_second_person_too` |
| Repeated number words exhausted the stack | Whole numbers are read without recursion. JSON nested too deeply inside a string stays text. | `test_long_repetitive_text_never_stops_the_audit`, `test_deeply_nested_text_in_a_payload_does_not_stop_the_audit` |

## Limits

- **Wording.** See the blind scores in the README. About a third of unfamiliar problem phrasings pass silently.
- **English (US) only.** Text rules are inconclusive for other declared languages, when most words are unknown, and when a
  turn is clearly in another language. That check uses word lists and ignores capital letters. It was tested on 104 short
  sentences by the author of the lists, not independently, and a short sentence in a language it has no words for can still
  pass. Under local triage, a turn that is nothing but the name of somebody who is not on record counts as not clearly
  English, so a person has to look.
- **One call leg.** Conference calls, warm transfers with several parties and post-transfer legs are not modelled.
- **One intake record per affected person.** Extra records are treated as follow-ups. If the records do not show whether
  they describe different people ("adult", two similar names, no case number), the second case is inconclusive. So is a
  name the caller never said, with no relation or age to link it.
- **Dose directions with unusual numbers are inconclusive**: digits read out one by one, "up to", "a couple", weekdays.
- **Special situations** (overdose, medication error, pregnancy exposure, lack of effect, misuse) are flagged for review, not
  judged.
- **Waivers bind to one exact trace.** Re-recording a call needs a new waiver.
- **No OTLP import.** Map traces to CallTrace or write an adapter plugin.
- **The egress guard is not a sandbox.** Native code can bypass Python audit hooks, and so can a socket that was opened
  before the guard. Only the triage worker is contained by the operating system.
- **Local triage needs 64-bit Windows**, about 2.3 GB of memory and a single reviewed model. ONNX Runtime can emit local
  Windows event-tracing records. The worker switches them off, and the container has no network to send them over, but
  the operating system's own diagnostics follow your Windows policy.
- **Triage reads words only.** It does not see tool calls, timing or identity checks, so it also flags correct behaviour.
- **The runner is text-level** with simulated timing.
- **Emergency and crisis wording, turn limits and the two-identifier minimum are operational policy**, not regulation.
  A clinical, privacy and safety owner should review the packs before use.
