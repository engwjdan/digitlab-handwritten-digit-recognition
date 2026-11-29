import unittest

import numpy as np
from PIL import Image, ImageDraw

from digitlab.images import predict_digit, preprocess_digit_image
from digitlab.modeling import benchmark_models, load_digits_dataset


class DatasetTests(unittest.TestCase):
    def test_builtin_dataset_has_expected_dimensions_and_classes(self):
        features, labels, images = load_digits_dataset()
        self.assertEqual(features.shape, (1797, 64))
        self.assertEqual(images.shape, (1797, 8, 8))
        self.assertEqual(set(np.unique(labels)), set(range(10)))


class ImagePreprocessingTests(unittest.TestCase):
    def test_white_paper_image_is_converted_to_model_input_range(self):
        image = Image.new("L", (28, 28), color=255)
        draw = ImageDraw.Draw(image)
        draw.line((14, 3, 14, 24), fill=0, width=4)

        features = preprocess_digit_image(image)

        self.assertEqual(features.shape, (64,))
        self.assertTrue(np.isfinite(features).all())
        self.assertGreater(float(features.max()), 0.0)
        self.assertGreaterEqual(float(features.min()), 0.0)
        self.assertLessEqual(float(features.max()), 16.0)

    def test_blank_image_is_rejected(self):
        with self.assertRaises(ValueError):
            preprocess_digit_image(Image.new("L", (24, 24), color=255))


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = benchmark_models(cv_folds=3, random_state=42)

    def test_benchmark_compares_three_models_and_selects_a_strong_one(self):
        comparison = self.result.comparison
        self.assertEqual(len(comparison), 3)
        self.assertEqual(comparison.iloc[0]["model"], self.result.best_model_name)
        self.assertGreater(float(comparison.iloc[0]["cv_accuracy_mean"]), 0.85)
        self.assertEqual(len(self.result.y_test), len(self.result.y_pred))

    def test_prediction_returns_a_digit_and_class_probabilities(self):
        # Use a held-out 8x8 example as a deterministic smoke test for inference.
        sample = self.result.X_test[0].reshape(8, 8)
        image = Image.fromarray(np.uint8(sample * (255.0 / 16.0)))
        prediction, scores = predict_digit(self.result.best_model, image)
        self.assertIn(prediction, range(10))
        self.assertEqual(prediction, int(self.result.y_pred[0]))
        self.assertEqual(set(scores), set(range(10)))
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
