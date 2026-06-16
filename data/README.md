# Data

The public version uses only synthetic data generated for this project.

## Public Demo Inputs

The repository may include a small allowlisted set of synthetic files so the
Streamlit demo works immediately after installation:

- `data/clients/Cliente_A/raw/demo_events.csv`
- `data/clients/Cliente_B/raw/demo_events.csv`
- `data/clients/Cliente_C/raw/demo_events.csv`
- `data/clients/Cliente_A/causal/demo_artifact.joblib`

These files do not contain real customer data.

## Regenerate the Demo

```bash
.venv/bin/python scripts/generate_demo_data.py
```

The command creates synthetic raw CSV files under `data/clients/Cliente_A`,
`Cliente_B`, and `Cliente_C`. They can then be processed with the normal
preprocessing scripts.

Most generated content under `data/clients/` remains ignored by Git. Only the
minimal synthetic demo inputs are allowlisted.
