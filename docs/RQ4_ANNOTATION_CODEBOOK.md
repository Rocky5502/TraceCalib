# RQ4 AIDev Uncertainty Annotation Codebook

## Unit and evidence boundary

The unit is one frozen AIDev pull request. Annotators may read the PR title/body and discussion
events observed by the dataset cutoff. They do not inspect merge state, closure state, commit count,
repository outcome summaries, or classifier predictions. Outcome fields are hidden from packets.

Labels are multi-label. Mark every category with direct textual evidence, then select one primary
category only when a dominant source of review friction is defensible. Presence means uncertainty
or unresolved concern is expressed in the record; it does not mean the agent caused the concern.

## Categories

- **specification**: unclear, incomplete, conflicting, or changing requirements, acceptance
  criteria, intended behavior, or scope;
- **approach**: uncertainty or disagreement about architecture, algorithm, design strategy,
  dependency choice, edit scope, or compatibility plan;
- **implementation**: concern about the correctness, completeness, maintainability, security, or
  code-level behavior of the proposed implementation;
- **testing**: missing, inadequate, failing, flaky, or unclear tests or validation evidence;
- **operational**: build, CI, deployment, environment, configuration, packaging, permissions,
  performance-at-runtime, or other execution/operations concern;
- **none**: discussion contains no evidence for the five uncertainty categories;
- **unclear**: evidence is too incomplete or ambiguous to decide.

`none` and `unclear` cannot co-occur with a substantive category. Multiple substantive categories
may co-occur. Routine praise, bot status output, or a merge decision without a stated concern is not
category evidence.

## Required annotation fields

- `pr_id` and frozen split;
- five Boolean category labels plus `none` and `unclear`;
- optional primary category;
- event IDs or quoted spans supporting each positive label;
- confidence: low, medium, or high;
- short rationale;
- annotator pseudonym and timestamp.

## Independence and adjudication

Development examples may be discussed while refining the guide. The sealed validation split is
double-coded independently. Annotators cannot see outcomes, each other's labels, or classifier
outputs before agreement is computed. Adjudication retains both original records and the final
labels. Changes after the first sealed audit require a new version and are reported as exploratory.

## Actor validation

GitHub `user_type` is not accepted as proof that an account is human. A separate blinded audit
classifies sampled non-author `User` accounts as human, automation/agent, or unclear using public
profile evidence. The final actor rule and its validation metrics must be frozen before endpoints
are renamed from “candidate non-author User-account” to “human.”
