import CoreGraphics

/// What a person draws: strokes in the order they were made.
///
/// Any coordinate system works, as long as y points down. Position and size do not matter
/// for recognition.
struct Drawing: Equatable, Sendable {
    /// Each stroke holds the points from touching the canvas to lifting off again.
    private(set) var strokes: [[CGPoint]] = []
    private(set) var isDrawing = false

    init(strokes: [[CGPoint]] = []) {
        self.strokes = strokes.filter { !$0.isEmpty }
    }

    var isEmpty: Bool { strokes.isEmpty }

    /// Continues the current stroke, or starts a new one.
    mutating func addPoint(_ point: CGPoint) {
        if isDrawing {
            strokes[strokes.count - 1].append(point)
        } else {
            strokes.append([point])
            isDrawing = true
        }
    }

    mutating func endStroke() {
        isDrawing = false
    }
}
