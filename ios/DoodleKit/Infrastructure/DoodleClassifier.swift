import CoreAI
import Foundation

/// Runs the Core AI model produced by `uv run doodle-export`.
struct DoodleClassifier: DoodleClassifying {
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
        guard let modelURL = bundle.url(forResource: ModelContract.modelName, withExtension: "aimodelc")
            ?? bundle.url(forResource: ModelContract.modelName, withExtension: "aimodel")
        else { throw Failure.missingResource("\(ModelContract.modelName).aimodel") }
        guard let labelsURL = bundle.url(forResource: ModelContract.labelsName, withExtension: "json")
        else { throw Failure.missingResource("\(ModelContract.labelsName).json") }

        labels = try JSONDecoder().decode([String].self, from: Data(contentsOf: labelsURL))
        let model = try await AIModel(contentsOf: modelURL)
        guard let function = try model.loadFunction(named: ModelContract.functionName)
        else { throw Failure.missingFunction(ModelContract.functionName) }
        self.function = function
    }

    func classify(_ drawing: Drawing) async throws -> [Prediction] {
        guard let image = DoodleRasterizer.rasterize(drawing) else { return [] }
        return zip(labels, try await probabilities(for: image))
            .map(Prediction.init)
            .sorted { $0.probability > $1.probability }
    }

    /// Raw model output in the order of `labels`, for an image as described in `ModelContract`.
    func probabilities(for image: [Float]) async throws -> [Float] {
        let shape = ModelContract.inputShape
        guard image.count == shape.reduce(1, *) else { throw Failure.unexpectedInput }

        let input = NDArray(scalars: image, shape: shape)
        var outputs = try await function.run(inputs: [ModelContract.inputName: input])
        guard let output = outputs.remove(ModelContract.outputName)?.ndArray,
              output.shape == [1, labels.count], output.scalarType == .float32
        else { throw Failure.unexpectedOutput }

        let stride = output.strides[1]
        return output.view(as: Float.self).withUnsafePointer { pointer, _, _ in
            labels.indices.map { pointer[$0 * stride] }
        }
    }
}
