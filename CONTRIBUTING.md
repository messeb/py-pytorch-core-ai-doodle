# Contributing to Doodle

Thank you for your interest in contributing!

## Development Setup

1. Fork and clone the repository
2. Install dependencies: `uv sync`
3. Run tests: `uv run pytest` and
   `xcodebuild test -project ios/Doodle.xcodeproj -scheme DoodleTests -destination 'platform=macOS'`
4. Create a feature branch: `git checkout -b feat/my-feature`

## How to Contribute

### Reporting Bugs

- Search existing issues before opening a new one
- Include reproduction steps, expected vs actual behavior, and environment details

### Suggesting Features

- Open an issue with the `enhancement` label
- Explain the use case, not just the feature

### Submitting Pull Requests

1. Ensure all tests pass and linting is clean
2. Update `CHANGELOG.md` under `[Unreleased]`
3. Open a PR against `main` with a descriptive title
4. Address review feedback

## Code Review Standards

- All PRs require at least one approving review
- CI checks must pass before merge
- Breaking changes require discussion in an issue first

## Commit Message Convention

Use [Conventional Commits](https://www.conventionalcommits.org):

- `feat:` new feature
- `fix:` bug fix
- `docs:` documentation only
- `chore:` maintenance

## Code Style

- Python: `uv run ruff check` and `uv run ruff format`
- Xcode project: edit `ios/project.yml`, then run `xcodegen` in `ios/`. Do not edit the `.xcodeproj`.
- Model contract: change `src/doodle/domain/contract.py` and `ios/DoodleKit/Domain/ModelContract.swift` together.
- Layers and terms are described under *Architecture* in the [README](README.md).
