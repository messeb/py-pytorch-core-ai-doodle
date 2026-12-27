/// What the app relies on in the published model.
///
/// The Python side is `src/doodle/domain/contract.py`. `ModelContractTests` checks these
/// values against the bundled model. Change both together.
enum ModelContract {
    static let modelName = "DoodleClassifier"
    static let labelsName = "labels"
    static let functionName = "main"
    static let inputName = "image"
    static let outputName = "probabilities"

    /// The input is a square image, row by row from the top left: ink = 1, paper = 0.
    static let imageSize = 28
    static let inputShape = [1, 1, imageSize, imageSize]
}
