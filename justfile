# Print this help documentation
help:
    just --list

# Sync dependencies for the environment
sync:
    uv sync

# Run linting
lint:
    ruff format --check
    ruff check

# Run formatting
format:
    ruff format
    ruff check --fix

# Run pytest regression suite
test:
    uv run pytest -v

# Build reproducible Tableau export tables (Parquet + CSV)
export-tableau:
    uv run -m eavs.export_tableau
