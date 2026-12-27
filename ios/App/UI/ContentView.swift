import SwiftUI

struct ContentView: View {
    @State private var model = DrawingViewModel { try await DoodleClassifier() }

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
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: 600)
            .padding()
            .frame(maxWidth: .infinity)
            .navigationTitle("Draw something")
            .toolbar {
                Button("Clear", action: model.clear)
                    .disabled(model.drawing.isEmpty)
            }
        }
        .task { await model.load() }
    }

    /// Always takes the height of three rows, so the canvas keeps its size when results appear.
    private var results: some View {
        VStack(spacing: 12) {
            ForEach(0..<DrawingViewModel.resultCount, id: \.self) { index in
                let prediction = model.predictions.indices.contains(index) ? model.predictions[index] : nil
                ResultRow(prediction: prediction)
                    .opacity(prediction == nil ? 0 : 1)
                    .accessibilityHidden(prediction == nil)
            }
        }
        .overlay {
            switch model.status {
            case .loading: ProgressView("Preparing model…")
            case .failed(let message): Label(message, systemImage: "exclamationmark.triangle")
            case .ready: EmptyView()
            }
        }
    }
}
