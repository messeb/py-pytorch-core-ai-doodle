# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/) and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- PyTorch training pipeline for a 20-label doodle classifier on Quick, Draw! data
- Export to a Core AI `.aimodel`, checked against PyTorch
- SwiftUI demo app for iPhone and Mac
- Tests for the model contract, stroke building and the view model

### Changed

- Python and Swift code is organised in domain, application and infrastructure layers
- `DoodleClassifier.classify(strokes:)` is now `classify(_:)` and takes a `Drawing`
- `CLASSES` is now `LABELS` in `src/doodle/domain/labels.py`

### Fixed

- The canvas and the drawing scale with the window on macOS
- A model that fails verification, or returns NaN, no longer replaces the one in the app
- An error message no longer stays on screen after a later drawing is recognised
- Dragging outside the canvas no longer distorts what the model sees
- Interrupted downloads and outdated data files are detected
