#!/usr/bin/env bash
set -euo pipefail

.venv/bin/pytest tests
.venv/bin/python scripts/check_public.py
