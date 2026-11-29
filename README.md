# DigitLab: Handwritten Digit Recognition

A reproducible computer-vision study that benchmarks classical machine-learning models on handwritten digits, explains the evaluation workflow, and predicts a digit from an uploaded image.

**Author:** Wjdan Saad<br>
**Focus:** Data Science · Computer Vision · Model Evaluation

![DigitLab model comparison and holdout confusion matrix](assets/benchmark-preview.png)

## Project question

How well can compact, classical machine-learning models recognize handwritten digits, and how should their performance be compared without selecting a model on the test set?

## Dataset

The project uses scikit-learn's built-in `load_digits` dataset: 1,797 labeled grayscale images, each 8 × 8 pixels, covering digits 0–9. Pixel intensities range from 0 to 16. The dataset is fetched from the installed scikit-learn package, so no external download, account, or API key is required.

## What it does

- Compares Logistic Regression, an RBF Support Vector Machine, and Random Forest.
- Uses a stratified 80/20 train/test split and five-fold stratified cross-validation on the training split.
- Selects the best model using cross-validation only, then reports its final holdout results.
- Reports accuracy, macro-F1, a classification report, and a confusion matrix.
- Preprocesses a user-supplied image to match the model's 8 × 8 grayscale input and returns class probabilities.
- Includes a Jupyter walkthrough and automated tests.

The split and model settings are fixed with a documented random seed for reproducibility. Scores are generated locally; they are not hard-coded into the notebook or README.

## Repository structure

```text
.
├── src/digitlab/
│   ├── cli.py             # training, evaluation, and optional image prediction
│   ├── images.py          # image preprocessing and inference
│   ├── modeling.py        # dataset loading and model comparison
│   └── visualization.py  # comparison and confusion-matrix figures
├── tests/                 # deterministic unit and model-quality tests
├── notebooks/             # guided analysis
├── outputs/               # generated artifacts (ignored by Git)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick start

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/engwjdan/digitlab-handwritten-digit-recognition.git
cd digitlab-handwritten-digit-recognition
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and compare models

```bash
digitlab --output-dir outputs
```

The command prints the benchmark table and creates:

- `outputs/model_comparison.csv`
- `outputs/classification_report.json`
- `outputs/confusion_matrix.png`
- `outputs/model_comparison.png`
- `outputs/best_digit_model.joblib`

These generated artifacts are intentionally excluded from Git and can be recreated with the command above.

## Predict a digit from an image

Use a clear image containing one centered digit. The preprocessing step converts it to grayscale, detects whether the background should be inverted, crops and pads the digit, then resizes it to 8 × 8 pixels.

```bash
digitlab --image path/to/handwritten_digit.png --output-dir outputs
```

The CLI trains and evaluates the benchmark, then reports the top class probabilities for the supplied image. Prediction quality can vary with handwriting, lighting, image contrast, and alignment; the small 8 × 8 dataset limits how faithfully real-world images can be represented.

## Run the notebook

Open [`notebooks/digitlab_walkthrough.ipynb`](./notebooks/digitlab_walkthrough.ipynb) in Jupyter or Google Colab. It installs the project, inspects sample digits, runs the benchmark, and visualizes the results.

## Run tests

```bash
python -m unittest discover -s tests -v
```

The tests use the packaged dataset and small in-memory images; they do not download data or access external services.

## Responsible use and license

This is an educational demonstration, not a production handwriting-recognition service. The project uses the dataset bundled with scikit-learn and makes no network requests during training. A software license has not been selected; reuse rights remain unspecified until the author chooses one.

---

# النسخة العربية

مشروع تعلّم آلي ورؤية حاسوبية يقارن بين الانحدار اللوجستي وSVM وRandom Forest للتعرّف على الأرقام المكتوبة يدويًا، باستخدام مجموعة `load_digits` المرفقة مع scikit-learn. يتضمن تقسيمًا طبقيًا للبيانات، تحققًا متقاطعًا، مقاييس تقييم، مصفوفة التباس، وتجربة للتنبؤ من صورة يرفعها المستخدم.

لا يحتاج المشروع إلى تنزيل بيانات خارجية أو مفتاح API. شغّليه بعد تثبيت الاعتماديات بالأمر `pip install -r requirements.txt`، ثم نفّذي `digitlab --output-dir outputs`. وللتجربة على صورة رقم واحدة استخدمي `digitlab --image path/to/image.png`.

هذا نموذج تعليمي؛ دقته على الصور الواقعية قد تتأثر بالإضاءة وحجم الرقم وتمركزه، لأن بيانات التدريب صور صغيرة بحجم 8×8. لم تُضف رخصة للمستودع بعد، لذا تبقى أذونات إعادة الاستخدام غير محددة إلى أن تختاري رخصة مناسبة.
