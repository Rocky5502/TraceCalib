# Failure-Stage Annotation Codebook

## Labels

- **specification**: the task intent is missing, ambiguous, or misinterpreted;
- **retrieval**: required repository evidence was not found or irrelevant evidence dominated;
- **planning**: the selected change strategy or edit scope is unsuitable;
- **generation**: the implemented patch is syntactically or semantically defective given the plan;
- **execution**: tests/tools/environment were used incorrectly or produced unresolved operational failure;
- **repair**: repair cycles oscillate, reverse progress, or repeat without useful evidence;
- **multi-causal**: two or more stages have independently material evidence and no defensible primary;
- **unclear**: available evidence is insufficient.

## Required fields

Every annotation records `primary_stage`, zero or more `secondary_stages`, `evidence_steps`, a
short `rationale`, and annotator `confidence`. Infrastructure/provider failures are excluded from
failure-stage annotation and retain their operational status.

## Procedure

Two annotators independently label the double-coded subset without seeing model predictions.
Pre-adjudication agreement is computed before discussion. Adjudication preserves both original
labels and the final label. Perturbation provenance is context, not automatic ground truth.
