import SwiftUI

/// A square canvas. Strokes are stored in 0...1 coordinates, so they scale with it.
struct DrawingCanvas: View {
    let model: DrawingViewModel
    @GestureState private var isTouching = false

    var body: some View {
        GeometryReader { proxy in
            let side = proxy.size.width
            Canvas { context, _ in
                for stroke in model.drawing.strokes {
                    let points = stroke.map { CGPoint(x: $0.x * side, y: $0.y * side) }
                    var path = Path()
                    path.addLines(points.count > 1 ? points : points + points)
                    context.stroke(
                        path, with: .color(.primary),
                        style: StrokeStyle(lineWidth: side * 0.028, lineCap: .round, lineJoin: .round)
                    )
                }
            }
            .contentShape(.rect)
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        guard side > 0 else { return }
                        // Dragging outside continues along the edge, so the model sees what the user sees.
                        model.addPoint(CGPoint(
                            x: min(max(value.location.x / side, 0), 1),
                            y: min(max(value.location.y / side, 0), 1)
                        ))
                    }
                    .updating($isTouching) { _, isTouching, _ in isTouching = true }
                    .onEnded { _ in model.endStroke() }
            )
            // The system can cancel a drag without calling onEnded.
            .onChange(of: isTouching) { if !isTouching { model.endStroke() } }
        }
        .aspectRatio(1, contentMode: .fit)
        .background(.quaternary, in: .rect(cornerRadius: 24))
        .accessibilityLabel("Drawing canvas")
    }
}
