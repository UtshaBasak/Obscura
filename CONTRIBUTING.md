# Contributing to Obscura

Thanks for your interest.

## What is welcome

- **Bug reports and ideas:** open an issue with the templates.
- **Security problems:** report them privately as described in [SECURITY.md](SECURITY.md).

Code contributions from outside are not accepted at the moment: the repository documents one
finished competition entry. Please describe the change you have in mind in an issue instead. The
[MIT License](LICENSE) lets you fork and change the code.

## Development setup

```bash
uv sync
uv run pre-commit install
```

## Before opening a pull request

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov
uv run pre-commit run --all-files
```

## Conventions

- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/).
- **Tests:** synthetic data only, no network, fixed seeds.
- **Numbers:** result tables are generated from `results/*.json` by
  `python -P src/results.py readme`; a test checks that the README matches.
- **Changelog:** add a line under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md).

## Data rules

Never commit competition files, sample identifiers, predictions, or features from which the data
could be rebuilt. `.gitignore` blocks the usual files and a test checks the tracked ones.

## Code of conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
