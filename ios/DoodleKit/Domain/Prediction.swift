/// One guess about what a drawing shows.
struct Prediction: Identifiable, Equatable, Sendable {
    let label: String
    let probability: Float
    var id: String { label }
}
