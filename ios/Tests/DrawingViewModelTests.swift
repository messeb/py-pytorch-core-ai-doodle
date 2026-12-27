import CoreGraphics
import Testing

/// Predicts the number of strokes as the label, and fails for drawings with `failingCount`.
private struct FakeClassifier: DoodleClassifying {
    struct Broken: Error {}
    let labels = ["1", "2", "3"]
    var failingCount = 0

    func classify(_ drawing: Drawing) async throws -> [Prediction] {
        if drawing.strokes.count == failingCount { throw Broken() }
        return [Prediction(label: "\(drawing.strokes.count)", probability: 1)]
    }
}

@MainActor
struct DrawingViewModelTests {
    private func drawStroke(_ model: DrawingViewModel) {
        model.addPoint(.zero)
        model.endStroke()
    }

    @Test func classifiesAfterEachStroke() async {
        let model = DrawingViewModel { FakeClassifier() }
        await model.load()
        #expect(model.status == .ready)
        #expect(model.labels == ["1", "2", "3"])
        drawStroke(model)
        await model.classification?.value
        #expect(model.predictions.map(\.label) == ["1"])
        drawStroke(model)
        await model.classification?.value
        #expect(model.predictions.map(\.label) == ["2"])
    }

    @Test func classifiesWhatWasDrawnWhileLoading() async {
        let model = DrawingViewModel { FakeClassifier() }
        drawStroke(model)
        #expect(model.classification == nil)
        await model.load()
        await model.classification?.value
        #expect(model.predictions.map(\.label) == ["1"])
    }

    @Test func clearDiscardsAPendingResult() async {
        let model = DrawingViewModel { FakeClassifier() }
        await model.load()
        drawStroke(model)
        let pending = model.classification
        model.clear()
        await pending?.value
        #expect(model.drawing.isEmpty)
        #expect(model.predictions.isEmpty)
    }

    @Test func recoversAfterAFailedClassification() async {
        let model = DrawingViewModel { FakeClassifier(failingCount: 1) }
        await model.load()
        drawStroke(model)
        await model.classification?.value
        #expect(model.status == .failed("Broken()"))
        drawStroke(model)
        await model.classification?.value
        #expect(model.status == .ready)
        #expect(model.predictions.map(\.label) == ["2"])
    }

    @Test func reportsAModelThatCannotBeLoaded() async {
        let model = DrawingViewModel { throw FakeClassifier.Broken() }
        await model.load()
        #expect(model.status == .failed("Broken()"))
    }
}
