import SwiftUI

struct ResultRow: View {
    let prediction: Prediction?

    var body: some View {
        let probability = min(max(prediction?.probability ?? 0, 0), 1)
        ProgressView(value: probability) {
            HStack {
                Text(prediction?.label.capitalized ?? " ")
                Spacer()
                Text(probability, format: .percent.precision(.fractionLength(0)))
                    .monospacedDigit()
            }
        }
    }
}
