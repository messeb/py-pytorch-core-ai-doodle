import CoreAI
import CoreGraphics
import Foundation

/// Runs the Core AI model produced by `uv run doodle-export`.
struct DoodleClassifier: Sendable {
    struct Prediction: Identifiable, Equatable, Sendable {
        let label: String
        let probability: Float
        var id: String { label }
    }

    enum Failure: Error {
        case missingResource(String)
        case missingFunction(String)
        case unexpectedInput
        case unexpectedOutput
    }

    let labels: [String]
    private let function: InferenceFunction

    /// Loading specializes the model for this device, so do it once and keep the instance.
    init(bundle: Bundle = .main) async throws {
        // Xcode compiles .aimodel to .aimodelc; accept the source format as well.
        guard let modelURL = bundle.url(forResource: "DoodleClassifier", withExtension: "aimodelc")
            ?? bundle.url(forResource: "DoodleClassifier", withExtension: "aimodel")
        else { throw Failure.missingResource("DoodleClassifier.aimodel") }
        guard let labelsURL = bundle.url(forResource: "labels", withExtension: "json")
        else { throw Failure.missingResource("labels.json") }

        labels = try JSONDecoder().decode([String].self, from: Data(contentsOf: labelsURL))
        let model = try await AIModel(contentsOf: modelURL)
        guard let function = try model.loadFunction(named: "main")
        else { throw Failure.missingFunction("main") }
        self.function = function
    }

    /// Classifies finger strokes. Returns predictions sorted by probability.
    func classify(strokes: [[CGPoint]]) async throws -> [Prediction] {
        guard let pixels = DoodleRasterizer.rasterize(strokes) else { return [] }
        return try await classify(pixels: pixels)
    }

    /// Classifies a 28x28 row-major image with ink = 1 and paper = 0.
    func classify(pixels: [Float]) async throws -> [Prediction] {
        let probabilities = try await probabilities(for: pixels)
        return zip(labels, probabilities)
            .map(Prediction.init)
            .sorted { $0.probability > $1.probability }
    }

    /// Raw model output, in the order of `labels`.
    func probabilities(for pixels: [Float]) async throws -> [Float] {
        let side = DoodleRasterizer.side
        guard pixels.count == side * side else { throw Failure.unexpectedInput }

        let image = NDArray(scalars: pixels, shape: [1, 1, side, side])
        var outputs = try await function.run(inputs: ["image": image])
        guard let output = outputs.remove("probabilities")?.ndArray,
              output.shape == [1, labels.count], output.scalarType == .float32
        else { throw Failure.unexpectedOutput }

        let stride = output.strides[1]
        return output.view(as: Float.self).withUnsafePointer { pointer, _, _ in
            labels.indices.map { pointer[$0 * stride] }
        }
    }
}
