import CoreGraphics
import Foundation
import Testing

/// Drawings from the held-out test split, written by `uv run doodle-export --fixtures 5`.
struct Fixture: Decodable {
    let label: String
    let strokes: [[[Double]]]  // Quick, Draw! format: per stroke [[x0, x1, …], [y0, y1, …]]
    let bitmap: [Float]
    let probabilities: [Float]

    var drawing: Drawing {
        Drawing(strokes: strokes.map { zip($0[0], $0[1]).map { CGPoint(x: $0, y: $1) } })
    }

    static let bundle = Bundle(for: Token.self)

    static func load() throws -> [Fixture] {
        let url = try #require(bundle.url(forResource: "fixtures", withExtension: "json"))
        return try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: url))
    }

    private final class Token {}
}
