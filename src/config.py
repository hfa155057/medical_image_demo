from pathlib import Path


# ---------------------------------------------------------
# 專案路徑
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "bloodmnist_64.npz"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
)

METRICS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)

MODEL_DIR = PROJECT_ROOT / "models"


# ---------------------------------------------------------
# 建立輸出資料夾
# ---------------------------------------------------------
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 模型與資料設定
# ---------------------------------------------------------
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64
IMAGE_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)

INPUT_SHAPE = (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    3,
)

NUM_CLASSES = 8
BATCH_SIZE = 32
RANDOM_SEED = 42


# ---------------------------------------------------------
# 類別名稱
# ---------------------------------------------------------
CLASS_NAMES = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature granulocytes",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet",
]

# ---------------------------------------------------------
# CNN 訓練設定
# ---------------------------------------------------------
EPOCHS = 2
LEARNING_RATE = 0.001

BEST_CNN_MODEL_PATH = (
    MODEL_DIR / "best_cnn.keras"
)

FINAL_CNN_MODEL_PATH = (
    MODEL_DIR / "final_cnn.keras"
)

CNN_HISTORY_PATH = (
    METRICS_DIR / "cnn_training_history.csv"
)

CNN_SUMMARY_PATH = (
    METRICS_DIR / "cnn_model_summary.txt"
)

CNN_CURVE_PATH = (
    FIGURE_DIR / "cnn_training_curves.png"
)

# ---------------------------------------------------------
# CNN 測試集評估輸出
# ---------------------------------------------------------
CNN_TEST_SUMMARY_PATH = (
    METRICS_DIR / "cnn_test_summary.csv"
)

CNN_PER_CLASS_METRICS_PATH = (
    METRICS_DIR / "cnn_per_class_metrics.csv"
)

CNN_CLASSIFICATION_REPORT_PATH = (
    METRICS_DIR / "cnn_classification_report.txt"
)

CNN_PREDICTIONS_PATH = (
    METRICS_DIR / "cnn_test_predictions.csv"
)

CNN_CONFUSION_MATRIX_PATH = (
    FIGURE_DIR / "cnn_confusion_matrix.png"
)

CNN_NORMALIZED_CONFUSION_MATRIX_PATH = (
    FIGURE_DIR
    / "cnn_normalized_confusion_matrix.png"
)

CNN_MISCLASSIFIED_PATH = (
    FIGURE_DIR / "cnn_misclassified_samples.png"
)