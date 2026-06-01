"""Class labels and display colors used throughout the project."""

NUM_CLASSES = 7
NUM_CHANNELS = 8
BACKGROUND_CLASS = 6

CLASS_NAME_TO_LABEL = {
    "Seagrass": 0,
    "Coral": 1,
    "Macroalgae": 2,
    "Sand": 3,
    "Land": 4,
    "Ocean": 5,
    "Background": 6,
}

COLOR_MAP = {
    0: [134, 164, 117],
    1: [255, 127, 80],
    2: [101, 138, 42],
    3: [203, 189, 147],
    4: [139, 98, 76],
    5: [127, 205, 255],
    6: [0, 0, 0],
}
