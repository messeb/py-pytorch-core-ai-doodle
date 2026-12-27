import CoreGraphics
import Testing

struct DrawingTests {
    private let a = CGPoint(x: 0, y: 0), b = CGPoint(x: 1, y: 1)

    @Test func pointsBelongToOneStrokeUntilItEnds() {
        var drawing = Drawing()
        drawing.addPoint(a)
        drawing.addPoint(b)
        drawing.endStroke()
        drawing.addPoint(a)
        #expect(drawing.strokes == [[a, b], [a]])
    }

    @Test func emptyStrokesAreDropped() {
        #expect(Drawing(strokes: [[], []]).isEmpty)
        #expect(Drawing(strokes: [[], [a]]).strokes == [[a]])
    }
}
