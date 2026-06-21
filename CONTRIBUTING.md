# Contributing to HailMary

Thank you for helping improve HailMary. Contributions that strengthen clinical safety, accessibility, test coverage, documentation, data privacy, or model evaluation are especially welcome.

## Development workflow

1. Fork the repository and create a focused branch from `main`.
2. Set up the backend and Flutter client using the root README.
3. Keep pull requests small and describe the problem, solution, and verification performed.
4. Add or update tests when behavior changes.
5. Run the relevant checks before opening a pull request.

```bash
# Backend
python -m compileall backend mltb-main/mltb_modules

# Flutter
cd frontend
flutter analyze
flutter test
```

## Engineering guidelines

- Never commit patient uploads, generated heatmaps, credentials, database files, or model caches.
- Treat all clinical outputs as decision-support signals, not diagnoses.
- Document data provenance, evaluation methods, and limitations for ML changes.
- Prefer environment variables over machine-specific URLs or secrets.
- Follow existing Python and Dart naming conventions and keep public interfaces documented.

## Reporting issues

Use a reproducible example, expected behavior, actual behavior, environment details, and relevant logs with personal or clinical data removed.

