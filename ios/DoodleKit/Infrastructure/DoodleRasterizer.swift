import CoreGraphics

/// Turns a drawing into the image the model was trained on.
///
/// This mirrors how Google rendered the Quick, Draw! bitmaps: scale the drawing to a
/// 256-unit box, centre it, and draw 16-unit round strokes with padding. If you change
/// anything here, accuracy drops even though the model itself is fine.
enum DoodleRasterizer {
    private static let side = ModelContract.imageSize
    private static let box: CGFloat = 256
    private static let lineWidth: CGFloat = 16
    private static let padding: CGFloat = 16 * 2 + lineWidth

    /// Returns row-major pixels from the top left, with ink = 1 and paper = 0,
    /// or `nil` if there is nothing to draw.
    static func rasterize(_ drawing: Drawing) -> [Float]? {
        let strokes = drawing.strokes
        let points = strokes.joined()
        guard let first = points.first else { return nil }
        var minX = first.x, maxX = first.x, minY = first.y, maxY = first.y
        for point in points {
            minX = min(minX, point.x)
            maxX = max(maxX, point.x)
            minY = min(minY, point.y)
            maxY = max(maxY, point.y)
        }

        var pixels = [UInt8](repeating: 0, count: side * side)
        let drawn = pixels.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(
                data: buffer.baseAddress,
                width: side, height: side,
                bitsPerComponent: 8, bytesPerRow: side,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGImageAlphaInfo.none.rawValue
            ) else { return false }

            // Core Graphics has its origin at the bottom left; strokes start at the top left.
            context.translateBy(x: 0, y: CGFloat(side))
            context.scaleBy(x: 1, y: -1)

            let unit = CGFloat(side) / (box + padding)
            context.scaleBy(x: unit, y: unit)
            context.translateBy(x: (box + padding) / 2, y: (box + padding) / 2)

            let extent = max(maxX - minX, maxY - minY)
            let scale = extent > 0 ? (box - 1) / extent : 1
            let centerX = (minX + maxX) / 2, centerY = (minY + maxY) / 2

            context.setStrokeColor(gray: 1, alpha: 1)
            context.setLineWidth(lineWidth)
            context.setLineCap(.round)
            context.setLineJoin(.round)
            for stroke in strokes {
                let scaled = stroke.map {
                    CGPoint(x: ($0.x - centerX) * scale, y: ($0.y - centerY) * scale)
                }
                guard let start = scaled.first else { continue }
                context.move(to: start)
                // A tap has one point; a zero-length line still draws a round dot.
                for point in scaled.count > 1 ? scaled.dropFirst() : scaled[...] {
                    context.addLine(to: point)
                }
                context.strokePath()
            }
            return true
        }
        return drawn ? pixels.map { Float($0) / 255 } : nil
    }
}
