"""Optional CNN for real MFCC inputs (requires tensorflow; not used in demo).

Input: MFCC matrix (e.g. 40 coefficients x time frames) from librosa.feature.mfcc
on your own labelled recordings. Architecture mirrors the college project:
Conv2D blocks -> pooling -> dropout -> dense softmax over instrument classes.
"""
def build_model(input_shape=(40, 100, 1), num_classes=4):
    try:
        from tensorflow import keras
    except ImportError as e:
        raise RuntimeError("Install optional deps first: pip install tensorflow librosa numpy") from e
    m = keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.Conv2D(32, (3, 3), activation="relu"), keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation="relu"), keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Dropout(0.3), keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.3),
        keras.layers.Dense(num_classes, activation="softmax")])
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m
