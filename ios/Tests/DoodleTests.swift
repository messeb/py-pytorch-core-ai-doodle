import CoreGraphics
import Foundation
import Testing

/// Drawings from the held-out test split, written by `uv run doodle-export --fixtures 5`.
struct Fixture: Decodable {
    let label: String
    let strokes: [[[Double]]]  // Quick, Draw! format: per stroke [[x0, x1, …], [y0, y1, …]]
    let bitmap: [Float]
    let probabilities: [Float]

    var points: [[CGPoint]] {
        strokes.map { zip($0[0], $0[1]).map { CGPoint(x: $0, y: $1) } }
    }

    static let bundle = Bundle(for: Token.self)

    static func load() throws -> [Fixture] {
        let url = try #require(bundle.url(forResource: "fixtures", withExtension: "json"))
        return try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: url))
    }

    private final class Token {}
}

struct DoodleTests {
    @Test func modelMatchesPyTorch() async throws {
        let classifier = try await DoodleClassifier(bundle: Fixture.bundle)
        var worst: Float = 0
        for fixture in try Fixture.load() {
            let output = try await classifier.probabilities(for: fixture.bitmap.map { $0 / 255 })
            try #require(output.count == fixture.probabilities.count)
            for (actual, expected) in zip(output, fixture.probabilities) {
                worst = max(worst, abs(actual - expected))
            }
        }
        print("max difference to PyTorch: \(worst)")
        #expect(worst < 0.01)
    }

    @Test func rasterizerMatchesTrainingImages() throws {
        var total: Float = 0
        let fixtures = try Fixture.load()
        for fixture in fixtures {
            let pixels = try #require(DoodleRasterizer.rasterize(fixture.points))
            let difference = zip(pixels, fixture.bitmap).reduce(Float(0)) { $0 + abs($1.0 - $1.1 / 255) }
            total += difference / Float(pixels.count)
        }
        let mean = total / Float(fixtures.count)
        print("mean pixel difference to training images: \(mean)")
        #expect(mean < 0.03)
    }

    @Test func classifiesUnseenStrokes() async throws {
        let classifier = try await DoodleClassifier(bundle: Fixture.bundle)
        let fixtures = try Fixture.load()
        var correct = 0
        for fixture in fixtures {
            let best = try await classifier.classify(strokes: fixture.points).first
            correct += best?.label == fixture.label ? 1 : 0
        }
        print("stroke accuracy: \(correct)/\(fixtures.count)")
        #expect(Double(correct) / Double(fixtures.count) >= 0.85)
    }

    @Test func positionAndSizeDoNotMatter() throws {
        let strokes = try #require(Fixture.load().first).points
        let moved = strokes.map { $0.map { CGPoint(x: $0.x * 2 + 40, y: $0.y * 2 + 90) } }
        let original = try #require(DoodleRasterizer.rasterize(strokes))
        let transformed = try #require(DoodleRasterizer.rasterize(moved))
        #expect(zip(original, transformed).allSatisfy { abs($0 - $1) < 0.02 })
    }

    @Test func handlesEmptyAndSingleDotDrawings() throws {
        #expect(DoodleRasterizer.rasterize([]) == nil)
        #expect(DoodleRasterizer.rasterize([[]]) == nil)
        let dot = try #require(DoodleRasterizer.rasterize([[CGPoint(x: 5, y: 5)]]))
        // The dot is ~1.5 px wide and centred on a pixel corner, so four pixels share its ink.
        #expect(dot.filter { $0 > 0.3 }.count == 4)
    }
}
