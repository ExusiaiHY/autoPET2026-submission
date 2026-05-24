# Scripts

Utility scripts for autoPET 2026 Challenge development.

## Script Inventory

| Script | Purpose | Status |
|--------|---------|--------|
| `prepare_nnunet_dataset.py` | Symlink processed data into nnUNet raw format | Provisional (pending 2026-04-20 data re-release) |
| `check_data_compatibility.py` | Read-only check of dataset structure/naming/completeness | Ready |
| `check_longitudinal_ct_inventory.py` | Read-only inventory for Longitudinal CT zip/extracted data | Ready |
| `evaluate_interactive.py` | Evaluate predictions: Dice, DMM, AUC-Dice, AUC-DMM | Ready |
| `check_nnunetv2_setup.py` | Validate nnUNet v2 installation and path config | Ready |
| `nnunetv2_env.sh` | Activate venv + export nnUNet environment variables | Ready |
| `new_worklog_entry.py` | Generate timestamped worklog entry | Ready |
| `train_micro.py` | Micro-training sanity check (CPU, small data) | Ready |

## Usage

### nnUNet Environment Setup

```bash
source scripts/nnunetv2_env.sh
python scripts/check_nnunetv2_setup.py
```

### Data Preparation (Provisional)

```bash
# Check data compatibility first
python scripts/check_data_compatibility.py --data-dir data/processed/nnunet

# Create nnUNet raw dataset (symlinks)
python scripts/prepare_nnunet_dataset.py
```

Note: data preparation scripts treat current directory layout as provisional.
The 2026-04-20 official QIBA-aligned re-release may change naming/structure.

### Auxiliary Data Inventory

```bash
# Inspect the downloaded Longitudinal CT zip directly
python scripts/check_longitudinal_ct_inventory.py \
    --path data/downloads/fdat/Longitudinal_CT_v2.zip

# Or inspect an extracted directory and save a JSON summary
python scripts/check_longitudinal_ct_inventory.py \
    --path /path/to/Longitudinal_CT_v2 \
    --output-json outputs/data_reports/longitudinal_ct_summary.json

# Save both a high-level summary and a per-case manifest CSV
python scripts/check_longitudinal_ct_inventory.py \
    --path longCT/Longitudinal_CT_v2.zip \
    --output-json outputs/data_reports/longitudinal_ct_summary.json \
    --output-case-manifest-csv outputs/data_reports/longitudinal_ct_case_manifest.csv
```

### Evaluation

```bash
# Standard mode (single prediction per case)
python scripts/evaluate_interactive.py \
    --predictions-dir outputs/predictions \
    --references-dir data/processed/nnunet/labelsTr

# Interactive mode (step-wise predictions)
python scripts/evaluate_interactive.py \
    --predictions-dir outputs/predictions \
    --references-dir data/processed/nnunet/labelsTr \
    --interactive \
    --output outputs/eval_report.json
```

### Worklog

```bash
python3 scripts/new_worklog_entry.py "Entry title"
python3 scripts/new_worklog_entry.py --day-header "Day summary title"
```

## Related Documentation

- Project overview: [`README.md`](../README.md)
- Working conventions: [`CLAUDE.md`](../CLAUDE.md)
- Current progress: [`logs/worklog.md`](../logs/worklog.md)
- Detailed plan: [`docs/proposal.md`](../docs/proposal.md)
