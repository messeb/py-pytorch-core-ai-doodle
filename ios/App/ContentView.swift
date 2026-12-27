import SwiftUI

struct ContentView: View {
    @State private var model = DoodleModel()

    var body: some View {
        NavigationStack {
            VStack(spacing: 20) {
                DrawingCanvas(model: model)
                results
                Spacer(minLength: 0)
                if !model.labels.isEmpty {
                    Text("I know: \(model.labels.formatted(.list(type: .and)))")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .padding()
            .navigationTitle("Draw something")
            .toolbar {
                Button("Clear", action: model.clear)
                    .disabled(model.strokes.isEmpty)
            }
        }
        .task { await model.load() }
    }

    @ViewBuilder private var results: some View {
        switch model.status {
        case .loading:
            ProgressView("Preparing model…")
        case .failed(let message):
            Label(message, systemImage: "exclamationmark.triangle")
        case .ready:
            VStack(spacing: 12) {
                ForEach(model.predictions) { prediction in
                    ProgressView(value: min(max(prediction.probability, 0), 1)) {
                        HStack {
                            Text(prediction.label.capitalized)
                            Spacer()
                            Text(prediction.probability, format: .percent.precision(.fractionLength(0)))
                                .monospacedDigit()
                        }
                    }
                }
            }
        }
    }
}

private struct DrawingCanvas: View {
    let model: DoodleModel

    var body: some View {
        Canvas { context, _ in
            for stroke in model.strokes {
                var path = Path()
                path.addLines(stroke.count > 1 ? stroke : stroke + stroke)
                context.stroke(
                    path, with: .color(.primary),
                    style: StrokeStyle(lineWidth: 10, lineCap: .round, lineJoin: .round)
                )
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .background(.quaternary, in: .rect(cornerRadius: 24))
        .contentShape(.rect)
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { model.addPoint($0.location) }
                .onEnded { _ in model.endStroke() }
        )
        .accessibilityLabel("Drawing canvas")
    }
}
