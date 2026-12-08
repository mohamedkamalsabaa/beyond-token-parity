# V23 numerical extension (post hoc)

Overlay `checks/` and `extension/` from the extension archive onto the original repository root. Original numerical results and code are unchanged. Run from that root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python checks/test_risk_extension.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python checks/risk_extension.py --out reproduced_v23 --bootstrap 250
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python checks/risk_reference_extension.py --out reproduced_v23
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python checks/audit_numeric_stats.py results tables --code code --out reproduced_v23/original_audit
```

The two extension scripts use the original scored ledger, 10,000 random orders per split, calibration-only fitting, unchanged test workloads and the original 60-step grids. Risk ties maximize calibration mean utility; joint also protects the calibration worst-group utility. The bootstrap uses 250 fixed-policy cluster resamples at the 2.5% reference budget and 128 orders per replicate; nominal percentile intervals are exploratory, not multiplicity-adjusted or independent confirmation. All 160 synthetic exhaustive comparisons of the risk solver passed. The original numeric audit reproduced 575 displayed numeric cells, 90 sampled re-executions and 40 leave-one-article-out refits. The release archive originally lacked the four figure PDFs listed by its SHA256SUMS; all other listed files passed. This extension does not replace original figures or change the original manifest. The Overleaf project has its own four figures. The original archive does not contain raw generated text or human ratings, and no new inference or human annotation has been performed. Confirm redistribution rights before public release. The scripts apply historical public tariff rates to local token counts; this is not actual commercial billing.
