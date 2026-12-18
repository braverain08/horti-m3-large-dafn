# Compact result files

These files reproduce the numerical values reported in the revised manuscript.
Row-level prediction, target, probability, and repeated group arrays are omitted
to keep the repository small. Each JSON retains the fold and seed identifiers,
aggregate metrics, confusion matrices, and per-class metrics needed to audit the
reported results.

Full intermediate outputs can be regenerated with the commands in the repository
README. Use `tools/compact_results.py` to create the same compact representation.
