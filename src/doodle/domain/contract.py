"""The published model: what the iOS app relies on.

`ios/DoodleKit/Domain/ModelContract.swift` is the Swift side of this contract, and
`ModelContractTests.swift` checks it against the exported model. Change both together.

An image is IMAGE_SIZE x IMAGE_SIZE floats, row by row from the top left: ink = 1, paper = 0.
"""

MODEL_NAME = "DoodleClassifier"
FUNCTION_NAME = "main"
INPUT_NAME = "image"
OUTPUT_NAME = "probabilities"
IMAGE_SIZE = 28
INPUT_SHAPE = (1, 1, IMAGE_SIZE, IMAGE_SIZE)

# Largest accepted difference between a PyTorch and a Core AI probability.
TOLERANCE = 1e-2


def is_faithful(max_difference: float) -> bool:
    """Whether a converted model is close enough to publish. NaN is not."""
    return max_difference <= TOLERANCE
