"""Which drawings of each label are used for what. Counted from the start of each file."""

TRAIN_PER_LABEL = 5000
VAL_PER_LABEL = 500
TEST_PER_LABEL = 500
TOTAL_PER_LABEL = TRAIN_PER_LABEL + VAL_PER_LABEL + TEST_PER_LABEL

SPLITS = {
    "train": slice(0, TRAIN_PER_LABEL),
    "val": slice(TRAIN_PER_LABEL, TRAIN_PER_LABEL + VAL_PER_LABEL),
    "test": slice(TRAIN_PER_LABEL + VAL_PER_LABEL, TOTAL_PER_LABEL),
}
