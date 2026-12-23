# RQ4 AIDev Protocol Contract

## Status

**Cohort and annotation selection frozen; human-actor and uncertainty-category labels pending.**
The source cohort, outcome formulas, censoring boundary, and 300-PR annotation selection are fixed.
Association models must not run until actor validation and the sealed classifier validation pass.

## Source and population

- Dataset: `hao-li/AIDev` at exact revision
  `68ed5f4b80d27a9e057fc57567f38bd322ac73ec`.
- Unit: one unique row of `pull_request.parquet`, keyed by `pull_request.id`.
- Population: all 33,596 AIDev-pop agent-authored PRs in 2,807 repositories with strictly more
  than 100 GitHub stars. No outcome-based row filter is applied.
- Observation boundary: August 1, 2025 at 23:59:59 UTC, matching the pinned release's documented
  refresh boundary.
- Agent families: the source `agent` labels `OpenAI_Codex`, `Copilot`, `Devin`, `Cursor`, and
  `Claude_Code`; labels are not inferred from free text.
- Deduplication: duplicate PR IDs are fatal. Commit burden uses unique `(pr_id, sha)` pairs.

## Outcome definitions

| Outcome | Numerator or value | Denominator / population | Timing and source | Interpretation guard |
|---|---|---|---|---|
| Merged | `merged_at` is populated | All eligible PRs | `pull_request`; observed by cutoff | Disposition, not code correctness |
| Closed-unmerged | `closed_at` populated and `merged_at` absent | All eligible PRs | `pull_request`; descriptive sensitivity only | Never call rejection, failure, or incorrect code |
| Additional distinct commits | `max(nunique(sha) - 1, 0)` | PRs represented in `pr_commits` | Complete-case count model; 16 missing PRs excluded | Revision burden; not necessarily reviewer-requested rework |
| Explicit changes requested | At least one candidate non-author User-account review with state `CHANGES_REQUESTED` | All eligible PRs | `pr_reviews` | Review state, not final rejection; blocked pending actor validation |
| Time to first review | Hours from PR creation to first candidate non-author User-account review | All eligible PRs | Right-censor at closure or cutoff | Survival endpoint; blocked pending actor validation |
| Any intervention | At least one candidate non-author User-account issue comment, review, or corrected inline comment | All eligible PRs | Events must occur before closure/cutoff | Do not call human until actor validation passes |

GitHub's `user.type == "User"` is insufficient by itself: automation accounts can appear as
`User`. Candidate events also exclude the PR author by case-folded login. A manually audited actor
rule must be frozen and report precision/recall before the three human-labeled endpoints are used.

## Uncertainty-category annotation sample

The frozen sample contains 300 PR IDs with at least one non-author User-account discussion event
containing text. Each agent contributes 24 development and 36 sealed-validation PRs. Repositories
are assigned by `sha256(4815:repo_id) mod 5`: buckets 0–1 are development and 2–4 are validation,
so no repository appears in both partitions.

Annotators label evidence for specification, approach, implementation, testing, and operational
uncertainty, plus none/unclear and multi-label cases. Development labels may be used to refine the
classifier or instructions. Sealed-validation labels may be opened once for the final classifier
audit and may not be used for tuning. Two independent annotators double-code the validation set;
adjudication preserves both originals.

Required validity evidence before association modeling:

- macro-F1 and per-category precision, recall, and F1 on the sealed 180-PR validation split;
- prevalence and support for every category;
- inter-annotator agreement before adjudication;
- an error analysis by agent family and category;
- a prespecified adequacy decision. Inadequate validity stops confirmatory RQ4 modeling.

## Models and covariates

- merged and validated intervention/change-request outcomes: logistic mixed-effects model or a
  cluster-robust equivalent with repository clustering;
- additional distinct commits: overdispersion-checked count model, using a negative-binomial model
  if Poisson dispersion is inadequate;
- time to first validated human review: right-censored survival model with repository-clustered
  uncertainty or repository frailty where estimable;
- fixed covariates frozen before outcome fitting: agent family, log repository stars, primary
  language, PR creation month, and PR text-length controls;
- report adjusted associations with 95% intervals, multiplicity correction for planned category ×
  outcome tests, and repository-clustered sensitivity analyses.

All language is observational: categories are associated with review friction; no coefficient is a
causal effect. The strongest null/adverse result and sensitivity to actor rules, open PR censoring,
missing commit rows, and dominant repositories must be reported.

## Machine-readable sources

- acquisition: `data/manifests/downloaded/aidev.json`;
- audited aggregate cohort: `artifacts/frozen/aidev_rq4_cohort_profile.json`;
- unlabeled selection IDs: `data/manifests/frozen/aidev_rq4_annotation_sample.json`;
- aggregate private-packet plan: `artifacts/frozen/aidev_review_packet_plan.json`;
- generator: `scripts/profile_aidev_rq4.py`.

The outcome-blinded uncertainty packets and actor-review sheet are generated by
`scripts/build_aidev_review_packets.py`. Development labels, two independent sealed-validation
label sets, and the later adjudication are stored separately. The freezer preserves both original
validation records, computes pre-adjudication per-category agreement, and publishes a distinct
300-PR final-label artifact. Raw text, actor-review packets, and third-party rows remain outside Git.
