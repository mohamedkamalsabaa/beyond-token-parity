# Beyond Token Parity: The Price of Linguistic Justice in Large Language Model Services

**Mohamed Sabaa — Najran University**

Numerical research artifact, **1.7-v23**, corresponding to manuscript revision V23. This unified repository includes the original analysis and the post-hoc risk-allocation extension; no separate overlay is needed. The original scored ledger, archived results, inference code and runtime patches are preserved.

**Release status:** author approval of redistribution rights is still required. The MIT license applies only to authorized original software; see [license scope](LICENSE_SCOPE.md) and [third-party notices](THIRD_PARTY_NOTICES.md). No model weights, source datasets, raw prompts, gold spans, generated text or human ratings are included. This is a numerical reproduction artifact, not an independent end-to-end inference replication or a claim of publication/acceptance.

## Quick start (CPU only)

The verified environment is Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and Matplotlib 3.10.8. Install in an isolated environment. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python checks/reproduce_v23.py --quick
```

The quick check verifies the unified file hashes, runs all six original test programs, the independent mathematical checks, the 160 risk-policy exhaustive tests, and checks the 60 printed V23 policy-table cells, allocation consistency and risk-error summaries against the archived numerical data. It does not rerun benchmark inference.

## Reproduce original and V23 numerical analyses

```bash
python checks/reproduce_v23.py
```

This also reconstructs the 15 main case grids, checks the 575 original printed numeric cells, 135 policy evaluations per split, 90 sampled statistical replicates and 40 leave-one-article-out refits; reruns exact Telugu, risk baselines, figure generation, paired-label analysis, and both V23 extension scripts with 250 exploratory bootstrap replicates. Outputs are written to `reproduced_v23/` (or `--out DIRECTORY`); archived results are not overwritten. The run compares recomputed extension outputs with the archived CSVs. Solver ties and different software versions can cause alternative allocations, so investigate discrepancies rather than silently changing archived results. The older original analysis used NumPy 2.1.3, pandas 2.3.3 and SciPy 1.16.3. On Unix systems `sha256sum -c SHA256SUMS` is an optional equivalent integrity check.

Individual commands and file-to-manuscript correspondence: [REPRODUCIBILITY.md](REPRODUCIBILITY.md). The extension methodology and its historical packaging instructions are retained in [extension/README.md](extension/README.md); ignore the old overlay instruction because the files are already integrated.

## Repository layout

| Path | Contents |
|---|---|
| `code/`, `runtime_patches/` | Frozen original inference, evaluation, analysis, and runtime fixes |
| `checks/` | Original and V23 numerical verification scripts, unified runner |
| `results/` | Original scored ledger, case grids, archived statistical replicates and derived summaries |
| `extension/` | V23 post-hoc policies, allocations, uncertainty summaries, tariff and constrained-protocol comparisons |
| `tables/` | Frozen original seven table sources (numerically identical to V23) |
| `figures/` | Four figure PDFs copied from the V23 manuscript project; regenerated figure files need not be byte-identical |
| `provenance/` | Original audit records, original manifest and integration verification record |
| `SHA256SUMS` | Unified release integrity manifest |

The scored ledger contains 74,740 rows, including 61,000 primary rows. The separate older 3,360 cap predictions are represented by grouped numerical summaries only (78,100 total reported outputs). Opaque order-preserving item/cluster IDs are remapped by task; no mapping is released. Archived specs retain private ledger hashes for provenance; do not treat these as hashes of this redacted file or resume archived runs with a redacted ledger. V23 uses the same data; no new inference or human annotation occurred. Its risk extension is post hoc, based on calibration-only fitting, unchanged test workloads, 10,000 replay orders and two budget fractions. The 250-replicate intervals are exploratory, conditional on fixed allocations and not multiplicity-adjusted. Historical tariff calculations are hypothetical, not actual commercial billing.

## Source and tokenizer audit; full inference remains unrepeated
The original code documentation under `code/README.md` and `code/SOURCES.md` describes the private data pipeline and original configuration; it is historical and not a promise of current runtime compatibility. Full inference needs upstream source datasets, access to exact model revisions, an authorized HF token (environment only), GPU, old archives and documented runtime patches. Do not run inference with the numerical-only ledger. `checks/tydi_source_check.py` needs pandas and pyarrow plus the author's private final results archive. It does not download models or modify the archive. The initial TyDiQA extraction was blocked by missing pyarrow locally, but the subsequent Kaggle CPU closeout succeeded: 1,800 source items reconstructed, 9,000 matching prediction rows and zero overlap of clusters, exact contexts or context/question pairs across splits in all nine languages. The input-token recount matched 78,100/78,100 records across all 50 arms and five model revisions, with all template hashes matching. The five original reports are preserved under `provenance/final_cpu_audit/`; the audit module is `checks/final_cpu_source_audit.py`. The module requires the private original and repair archives and the final CPU results archive, plus the original tokenizer revisions; it cannot operate solely on the public numerical ledger. Output-token IDs cannot be exactly reconstructed from decoded text; no generation was repeated. No human evaluation occurred. See third-party notices. No claim of bitwise GPU equivalence or independent end-to-end replication is made.

## Citation

Use the accompanying `CITATION.cff` to cite this research software. The manuscript is not described as accepted or published.
