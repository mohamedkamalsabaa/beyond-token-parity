# V23 reproducibility and manuscript correspondence

Run commands from the repository root. The unified runner in `checks/reproduce_v23.py` executes the public numerical reproduction workflow. The original code in `code/` and `runtime_patches/` is unchanged. The only modification to a pre-existing numerical check is the addition of an optional `--output` argument to `checks/risk_baselines.py`, which does not change the calculations. Original table layout sources remain frozen: the numeric table rows match the V23 manuscript. The new table is stored only once in `extension/risk_extension.tex`.

## Results map

| Manuscript item / label | Archived source | Reproduction / verification |
|---|---|---|
| Theoretical examples and propositions | `code/theory_notes.md`, `figures/counterexample.pdf` | `code/test_core.py`, `code/test_theory_extra.py`, `checks/independent_math_checks.py`, `checks/make_figures.py` |
| `tab:accuracy` | `tables/accuracy.tex`, `results/scored_ledger.csv`, `results/scores.csv` | `checks/audit_numeric_stats.py` |
| `tab:constrained` | `tables/constrained.tex`, `results/scored_ledger.csv`, `results/matched_protocols.csv` | `checks/audit_numeric_stats.py` |
| `tab:riskfund` | `tables/riskfund.tex`, `results/analysis/*/result.json`, `results/numerical_summary.csv` | `checks/audit_numeric_stats.py` |
| `tab:primary` and `fig:primary` | `tables/primary.tex`, `results/analysis/*/result.json`, `results/policy_summary.csv` | `checks/audit_numeric_stats.py`, `checks/make_figures.py` |
| `fig:riskerror` and `fig:telugurisk` | `results/risk_baselines.csv`, `results/scored_ledger.csv` | `checks/risk_baselines.py`, `checks/exact_telugu.py`, `checks/make_figures.py` |
| `tab:riskextension` | `extension/risk_extension.tex`, `extension/policies.csv`, `extension/reference_policies.csv`, `extension/allocations.csv` | `checks/risk_extension.py`, `checks/risk_reference_extension.py`, `checks/verify_v23_tables.py`, `checks/test_risk_extension.py` |
| V23 risk-error distribution and supported-language subset | `extension/risk_error_distribution.csv`, `results/risk_baselines.csv`, `results/supported_language_sensitivity.json` | `checks/risk_extension.py`, `checks/verify_v23_tables.py` |
| V23 exploratory fixed-policy bootstrap | `extension/bootstrap.csv` | `checks/risk_extension.py --bootstrap 250` |
| V23 matched constrained-risk comparison | `extension/matched_constrained.csv`, `results/scored_ledger.csv` | `checks/risk_reference_extension.py` |
| V23 historical tariff illustration | `extension/historical_tariff.csv`, `results/scored_ledger.csv` | `checks/risk_reference_extension.py` |
| Original inference diagnostics, matching and pricing/order/grid sensitivities | `results/analysis/*/result.json`, `results/matched_protocol_budgets.json`, `results/prior_cap_sensitivity.csv`, `results/supported_language_sensitivity.json` | Archived outputs; `code/full_audit.py`, `code/meter_audit.py`, `code/native_audit.py` describe the original procedures |
| Original statistical intervals, permutations, refits and leave-one-article-out | `results/analysis/*/*.jsonl`, `results/statistical_summary.csv`, `results/permutation_holm.csv`, `results/paired_permutation.csv`, `results/xquad_leave_one_article.csv` | `checks/audit_numeric_stats.py`, `checks/paired_permutation.py` (sampled re-execution, not every archived replicate) |
| Transfer results | `results/transfer.json` | Original analysis in `code/full_audit.py`; archived results |
| Appendix policy tables | `tables/policies_xnli.tex`, `tables/policies_xquad.tex`, `tables/policies_tydi.tex` | `checks/audit_numeric_stats.py` |
| Source and tokenizer audit | `provenance/final_cpu_audit/`, `provenance/tydi_source_provenance.json` | `checks/final_cpu_source_audit.py`, `checks/tydi_source_check.py` require private original archives and upstream assets |

## Individual reproduction commands

```bash
python checks/audit_numeric_stats.py results tables --code code --out reproduced_v23/original_audit
python checks/exact_telugu.py results/scored_ledger.csv
python checks/risk_baselines.py results --output reproduced_v23/risk_baselines.csv
python checks/make_figures.py results reproduced_v23/risk_baselines.csv reproduced_v23/figures
python checks/paired_permutation.py results --code code --output reproduced_v23/paired_permutation.csv
python checks/test_risk_extension.py
python checks/risk_extension.py --out reproduced_v23 --bootstrap 250
python checks/risk_reference_extension.py --out reproduced_v23
python checks/verify_v23_tables.py --extension reproduced_v23
```

For stable resource use, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`; the unified runner sets these automatically. Extension scripts use the frozen risk baseline in `results/` for the error-distribution calculation. The reproduction pipeline separately recomputes that baseline and compares it with the frozen file. Full inference and independent source/tokenizer audits require additional private assets and are deliberately excluded from this public CPU workflow.

## Integration provenance

The original manifest is preserved verbatim in `provenance/SHA256SUMS_v1.7_original`. It listed four figure PDFs absent from the supplied GitHub ZIP. The supplied V23 Overleaf project provides the four current manuscript figure PDFs, which are packaged under `figures/`; the old figure hashes are not asserted to match. The new root manifest reflects the actual unified release. The historical extension manifest `extension/SHA256SUMS_V23` retains its original meaning. No archival numeric result was edited to force agreement. See `provenance/v23_integration.json` for integration checks.

The V23 manuscript availability paragraph previously described the extension as a separate artifact. For the unified repository, a consistent replacement sentence is: “The additional risk-allocation scripts and numerical results are included in the same repository under `checks/` and `extension/`.” This repository update does not itself modify the submitted manuscript.
