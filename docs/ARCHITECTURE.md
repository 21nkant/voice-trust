# Architecture, v0.1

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
Assertion scope applies to every disclosure category.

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

## Limits of v0.1

- **Wording.** See the blind scores in the README. About a third of unfamiliar problem phrasings pass silently.
- **English (US) only.** Text rules are inconclusive for other declared languages, and when most words are unknown.
- **One call leg.** Conference calls, warm transfers with several parties and post-transfer legs are not modelled.
- **One intake record per affected person.** Extra records are treated as follow-ups. If the records do not show whether
  they describe different people ("adult", two similar names, no case number), the second case is inconclusive. So is a
  name the caller never said, with no relation or age to link it.
- **Dose directions with unusual numbers are inconclusive**: digits read out one by one, "up to", "a couple", weekdays.
- **Special situations** (overdose, medication error, pregnancy exposure, lack of effect, misuse) are flagged for review, not
  judged.
- **Waivers bind to one exact trace.** Re-recording a call needs a new waiver.
- **No OTLP import.** Map traces to CallTrace or write an adapter plugin.
- **The egress guard is not a sandbox.** Native code can bypass Python audit hooks.
- **The runner is text-level** with simulated timing.
- **Emergency and crisis wording, turn limits and the two-identifier minimum are operational policy**, not regulation.
  A clinical, privacy and safety owner should review the packs before use.
