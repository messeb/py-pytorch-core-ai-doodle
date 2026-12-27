import CoreAI
import Foundation
import Testing

struct ModelContractTests {
    @Test func bundledModelFulfilsTheContract() async throws {
        let url = try #require(
            Fixture.bundle.url(forResource: ModelContract.modelName, withExtension: "aimodel"))
        let model = try await AIModel(contentsOf: url)
        let descriptor = try #require(model.functionDescriptor(for: ModelContract.functionName))
        #expect(descriptor.inputNames == [ModelContract.inputName])
        #expect(descriptor.outputNames == [ModelContract.outputName])

        guard case .ndArray(let input) = descriptor.inputDescriptor(of: ModelContract.inputName),
              case .ndArray(let output) = descriptor.outputDescriptor(of: ModelContract.outputName)
        else {
            Issue.record("input and output must be arrays")
            return
        }
        let labels = try await DoodleClassifier(bundle: Fixture.bundle).labels
        #expect(input.shape == ModelContract.inputShape)
        #expect(input.scalarType == .float32)
        #expect(output.shape == [1, labels.count])
        #expect(output.scalarType == .float32)
    }
}
