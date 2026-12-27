import Observation
import SwiftUI

@Observable @MainActor
final class DoodleModel {
    enum Status: Equatable {
        case loading, ready, failed(String)
    }

    private(set) var status = Status.loading
    private(set) var strokes: [[CGPoint]] = []
    private(set) var predictions: [DoodleClassifier.Prediction] = []
    private(set) var labels: [String] = []

    private var classifier: DoodleClassifier?
    private var isDrawing = false
    private var classification: Task<Void, Never>?

    func load() async {
        guard classifier == nil else { return }
        do {
            let loaded = try await DoodleClassifier()
            classifier = loaded
            labels = loaded.labels
            status = .ready
            classify()  // The user may have drawn while the model was loading.
        } catch {
            status = .failed(String(describing: error))
        }
    }

    func addPoint(_ point: CGPoint) {
        if isDrawing {
            strokes[strokes.count - 1].append(point)
        } else {
            strokes.append([point])
            isDrawing = true
        }
    }

    func endStroke() {
        isDrawing = false
        classify()
    }

    func clear() {
        classification?.cancel()
        strokes = []
        predictions = []
        isDrawing = false
    }

    private func classify() {
        guard let classifier, !strokes.isEmpty else { return }
        classification?.cancel()
        classification = Task { [strokes] in
            do {
                let result = try await classifier.classify(strokes: strokes)
                // Skip results for a drawing that has since changed or been cleared.
                if !Task.isCancelled { predictions = Array(result.prefix(3)) }
            } catch {
                if !Task.isCancelled { status = .failed(String(describing: error)) }
            }
        }
    }
}
