# TraceCalib-SE Feature Dictionary

The pilot feature table is `artifacts/pilot_results/pilot_features.csv`. All features below are
derived only from events available at or before the recorded trace endpoint. They validate the
feature-extraction path; they are not calibrated uncertainty estimates.

| Feature | Definition | Stage | Availability |
|---|---|---|---|
| `event_count` | Number of normalized trace events | all | online, black-box-common |
| `stage_coverage_count` | Number of six canonical stages represented | all | online, black-box-common |
| `stage_transition_count` | Adjacent events whose canonical stage changes | all | online, black-box-common |
| `action_count` | Events with a non-empty action | all | online, black-box-common |
| `unique_action_count` | Distinct non-empty action strings | all | online, black-box-common |
| `repeated_action_count` | Action count minus unique-action count | repair | online, black-box-common |
| `consecutive_repeated_action_count` | Adjacent identical non-empty actions | repair | online, black-box-common |
| `tool_error_count` | Events with a non-empty tool error | execution | online, black-box-common |
| `uncertainty_value_count` | Native uncertainty-map values observed | all | online, black-box-common |
| `input_tokens` | Recorded prompt-token total | all | online, black-box-common |
| `output_tokens` | Recorded completion-token total | generation | online, black-box-common |
| `tool_calls` | Recorded tool-call total | execution | online, black-box-common |
| `tests_run` | Recorded test-execution total | execution | online, black-box-common |
| `wall_seconds` | Run wall-clock duration | all | online, black-box-common |
| `<stage>_event_count` | Events assigned to one canonical stage | named stage | online, black-box-common |
| `<stage>_event_fraction` | Stage events divided by all run events | named stage | online, black-box-common |

Canonical stages are specification, retrieval, planning, generation, execution, and repair. Events
mapped to `other` remain in `event_count` but not the six stage-specific columns. Native uncertainty
maps were empty in the completed pilot; `uncertainty_value_count` therefore remains zero and must
not be described as a measured uncertainty score.

## Frozen-checkpoint candidate contract

`src/tracecalib/features/prefix.py` extracts the following outcome-blind features at 25%, 50%,
75%, and 100% progress. The extractor rejects gold, evaluation, final-label, hidden-test, and
post-intervention fields and never reads events after the requested checkpoint.

| Feature family | Members | Availability |
|---|---|---|
| Progress/accounting | `checkpoint`, `observed_progress`, `event_count` | online, black-box-common |
| Stage dynamics | `unique_stage_count`, `stage_transition_rate`, `stage_fraction_<stage>` | online, black-box-common |
| Token dynamics | `input_tokens`, `output_tokens`, `output_input_ratio` | online, black-box-common |
| Interaction dynamics | `model_event_fraction`, `tool_event_fraction`, `tool_error_fraction`, `test_event_fraction` | online, black-box-common |
| Search dynamics | `retrieval_reference_count` | online, black-box-common |
| Repetition/churn | `action_repeat_rate`, `prompt_repeat_rate`, `response_repeat_rate`, `observation_repeat_rate` | online, black-box-common |
| Native uncertainty | `uncertainty_mean_<key>` | online; access regime depends on key |

The scientific-pilot audit covers 143 valid runs and 572 checkpoint rows. Behavior-only extraction
passes, but the full contract remains `BLOCKED_INSTRUMENTATION`: verbal confidence, token
likelihood/entropy, self-consistency, and sample disagreement were not emitted. Those baselines
must be instrumented and smoke-tested before `protocol-v1` can freeze.

The candidate instrumentation records mean generated-token log probability and entropy on every
genuine local-model response. Exact three-sample consistency, token-set disagreement, and verbal
confidence are recorded by the standardized outcome-blind probe at each frozen checkpoint.
Auxiliary probe events are marked `measurement_only` and excluded from behavioral event, token,
and stage counts; their resource use remains separately accounted. The genuine six-cell
pre-outcome smoke covers both adapters and all three exact model revisions and passes with
schema-valid, reconstructable traces and zero missing measurements.
