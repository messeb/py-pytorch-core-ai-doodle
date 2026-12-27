import CoreGraphics
import Observation

@Observable @MainActor
final class DrawingViewModel {
    enum Status: Equatable {
        case loading, ready, failed(String)
    }

    static let resultCount = 3

    private(set) var status = Status.loading
    /// Points are relative to the canvas: (0, 0) is the top left, (1, 1) the bottom right.
    private(set) var drawing = Drawing()
    private(set) var predictions: [Prediction] = []
    private(set) var labels: [String] = []

    @ObservationIgnored private(set) var classification: Task<Void, Never>?
    @ObservationIgnored private var classifier: (any DoodleClassifying)?
    private let makeClassifier: @Sendable () async throws -> any DoodleClassifying

    init(makeClassifier: @escaping @Sendable () async throws -> any DoodleClassifying) {
        self.makeClassifier = makeClassifier
    }

    func load() async {
        guard classifier == nil else { return }
        do {
            let loaded = try await makeClassifier()
            classifier = loaded
            labels = loaded.labels
            status = .ready
            classify()  // The user may have drawn while the model was loading.
        } catch {
            status = .failed(String(describing: error))
        }
    }

    func addPoint(_ point: CGPoint) {
        drawing.addPoint(point)
    }

    func endStroke() {
        guard drawing.isDrawing else { return }
        drawing.endStroke()
        classify()
    }

    func clear() {
        classification?.cancel()
        drawing = Drawing()
        predictions = []
    }

    private func classify() {
        guard let classifier, !drawing.isEmpty else { return }
        classification?.cancel()
        classification = Task { [drawing] in
            // Skip the outcome if the drawing has since changed or been cleared.
            do {
                let result = try await classifier.classify(drawing)
                guard !Task.isCancelled else { return }
                predictions = Array(result.prefix(Self.resultCount))
                status = .ready
            } catch {
                guard !Task.isCancelled else { return }
                predictions = []
                status = .failed(String(describing: error))
            }
        }
    }
}
