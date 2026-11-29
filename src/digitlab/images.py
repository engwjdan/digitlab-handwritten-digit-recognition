"""Image preprocessing and single-image digit inference."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageOps


def preprocess_digit_image(image: Image.Image) -> np.ndarray:
    """Convert a handwritten digit image to the 64 features expected by sklearn.

    The expected model convention is a dark background with bright digit strokes,
    matching the built-in digits dataset. White-paper images are inverted based
    on their corner brightness. The returned intensities are scaled to [0, 16].
    """
    grayscale = image.convert("L")
    width, height = grayscale.size
    if width == 0 or height == 0:
        raise ValueError("The uploaded image is empty.")

    pixels = np.asarray(grayscale, dtype=np.uint8)
    corners = np.array(
        [pixels[0, 0], pixels[0, -1], pixels[-1, 0], pixels[-1, -1]],
        dtype=np.float32,
    )
    if float(corners.mean()) > 127:
        grayscale = ImageOps.invert(grayscale)

    # Preserve native sklearn samples exactly rather than cropping/padding them.
    if grayscale.size == (8, 8):
        native_values = np.asarray(grayscale, dtype=np.float32) * (16.0 / 255.0)
        return np.clip(native_values, 0.0, 16.0).reshape(64)

    grayscale = ImageOps.autocontrast(grayscale)
    mask = grayscale.point(lambda value: 255 if value > 20 else 0)
    bounds = mask.getbbox()
    if bounds is None:
        raise ValueError("No visible digit strokes were found in the image.")

    digit = grayscale.crop(bounds)
    pad = max(2, int(max(digit.size) * 0.18))
    side = max(digit.size) + 2 * pad
    canvas = Image.new("L", (side, side), color=0)
    offset = ((side - digit.width) // 2, (side - digit.height) // 2)
    canvas.paste(digit, offset)
    resized = canvas.resize((8, 8), Image.Resampling.LANCZOS)
    values = np.asarray(resized, dtype=np.float32) * (16.0 / 255.0)
    return np.clip(values, 0.0, 16.0).reshape(64)


def predict_digit(model: Any, image: Image.Image) -> tuple[int, dict[int, float]]:
    """Return the predicted digit and per-class probabilities for one image."""
    features = preprocess_digit_image(image).reshape(1, -1)
    prediction = int(model.predict(features)[0])
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        classes = model.classes_
        scores = {int(label): float(score) for label, score in zip(classes, probabilities)}
    else:
        scores = {prediction: 1.0}
    return prediction, scores
