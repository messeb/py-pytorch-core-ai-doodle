/// Recognises drawings. `DoodleClassifier` does it with Core AI; tests use a stand-in.
protocol DoodleClassifying: Sendable {
    /// Everything the classifier can recognise.
    var labels: [String] { get }

    /// Returns predictions sorted by probability, or none for an empty drawing.
    func classify(_ drawing: Drawing) async throws -> [Prediction]
}
