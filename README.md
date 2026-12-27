# Doodle: PyTorch → Core AI → iOS

Train a small doodle classifier in PyTorch, convert it to a Core AI `.aimodel`, and run it
on device in a SwiftUI app. You draw with your finger and the app guesses what it is.

| | |
|---|---|
| Training data | 120,000 drawings, 20 classes, from [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) (94 MB download) |
| Model | 3-block CNN, 28×28 grayscale input, 1.2 MB |
| Test accuracy | 96.3% on 10,000 held-out drawings |
| Training time | under 2 minutes on an Apple silicon GPU |

The trained model is checked in, so you can open the app without running any Python.

## Requirements

- [uv](https://docs.astral.sh/uv/) for the Python part
- Xcode 27 and macOS 27
- iOS 27 on a **real device**. The iOS Simulator SDK (checked with 27.3) has no Core AI
  framework. Without a device, run the app on your Mac.

## Run the app

```bash
open ios/Doodle.xcodeproj
```

Pick the `Doodle` scheme, then **My Mac** or your iPhone. For the iPhone, first choose your
team and a unique bundle identifier under *Signing & Capabilities*.

## Train your own model

```bash
uv sync
uv run doodle-data                  # download the training data
uv run doodle-train                 # writes artifacts/doodle.pt and metrics.json
uv run doodle-export --fixtures 5   # writes ios/Model and the Swift test fixtures
```

`doodle-export` runs 500 test drawings through both PyTorch and Core AI and fails if the
outputs differ.

To recognise other things, edit `CLASSES` in `src/doodle/config.py` and run the commands
again. There are [345 categories](https://github.com/googlecreativelab/quickdraw-dataset/blob/master/categories.txt).

## Use the model in your own app

1. Copy these files into your project:
   - `ios/Model/DoodleClassifier.aimodel` and `ios/Model/labels.json`
   - `ios/DoodleKit/DoodleClassifier.swift` and `ios/DoodleKit/DoodleRasterizer.swift`
2. Add `labels.json` to *Copy Bundle Resources*, and the model in one of the two ways below.
3. Call it:

```swift
let classifier = try await DoodleClassifier()   // once; loading is the slow part
let predictions = try await classifier.classify(strokes: strokes)   // [[CGPoint]]
print(predictions.first?.label ?? "nothing drawn")
```

| | Name | Shape | Values |
|---|---|---|---|
| Input | `image` | `[1, 1, 28, 28]` float32 | ink = 1, paper = 0 |
| Output | `probabilities` | `[1, 20]` float32 | sums to 1, order of `labels.json` |

### Compiling at build time

This project copies the `.aimodel` into the app unchanged, and Core AI prepares it for the
device on first launch. That works without extra Xcode components.

Apple's [documented setup](https://developer.apple.com/documentation/coreai/integrating-on-device-ai-models-in-your-app-with-core-ai)
puts the model in the *Compile Sources* phase instead. That needs the Metal Toolchain
(`xcodebuild -downloadComponent MetalToolchain`); without it the build fails with "Core AI
requires the Metal Toolchain". To switch, set `type: file` and `buildPhase: sources` for the
model in `ios/project.yml` and run `xcodegen` in `ios/`. This variant has not been tested here.

## Why this training data

- **It matches the app.** People drew these doodles by hand on screens, which is what the app asks for.
- **It is small.** Each class is one large file, and a range request fetches only the first 6,000 drawings.
- **It has a clear licence.** Quick, Draw! is published by Google under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep the attribution if you ship a model trained on it.

The app must draw strokes the way the training images were drawn. `DoodleRasterizer.swift`
does this, and a test compares it with the original images.

## Limits

- The model always picks one of its 20 classes, even for a scribble. Hide low probabilities,
  or train an "other" class, before using it in a real product.
- Quick, Draw! was drawn quickly by anonymous players, so some labels are wrong.

## Tests

```bash
uv run pytest
xcodebuild test -project ios/Doodle.xcodeproj -scheme DoodleTests -destination 'platform=macOS'
```

The Swift tests run on the Mac with drawings the model never saw in training. They check that
Core AI matches PyTorch, that the rasterizer matches the training images, and that raw
strokes are classified correctly.

## Layout

```
src/doodle/     config, data, model, train, export
tests/          Python tests
ios/App/        SwiftUI app
ios/DoodleKit/  the two Swift files to reuse
ios/Model/      exported model and labels
ios/Tests/      Swift tests and fixtures
ios/project.yml XcodeGen source for Doodle.xcodeproj
```
