from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import (
    BATCH_SIZE,
    BEST_CNN_MODEL_PATH,
    CLASS_NAMES,
    CNN_CLASSIFICATION_REPORT_PATH,
    CNN_CONFUSION_MATRIX_PATH,
    CNN_MISCLASSIFIED_PATH,
    CNN_NORMALIZED_CONFUSION_MATRIX_PATH,
    CNN_PER_CLASS_METRICS_PATH,
    CNN_PREDICTIONS_PATH,
    CNN_TEST_SUMMARY_PATH,
)
from src.data_loader import (
    build_dataset,
    load_data_splits,
)


CLASS_IDS = list(range(len(CLASS_NAMES)))


def load_best_cnn_model(
    model_path: Path = BEST_CNN_MODEL_PATH,
) -> tf.keras.Model:
    """
    載入驗證損失最低的 CNN 模型。
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"找不到模型：{model_path}\n"
            "請先執行：python train.py"
        )

    model = tf.keras.models.load_model(
        model_path
    )

    print(f"已載入最佳 CNN：{model_path}")

    return model


def evaluate_keras_model(
    model: tf.keras.Model,
    test_dataset: tf.data.Dataset,
) -> dict[str, float]:
    """
    使用 Keras evaluate 計算測試集的
    loss 與 accuracy。
    """
    evaluation_result = model.evaluate(
        test_dataset,
        verbose=1,
        return_dict=True,
    )

    return {
        key: float(value)
        for key, value in evaluation_result.items()
    }


def predict_test_dataset(
    model: tf.keras.Model,
    test_dataset: tf.data.Dataset,
    true_labels: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    取得測試集的預測機率與預測類別。
    """
    probabilities = model.predict(
        test_dataset,
        verbose=1,
    )

    if probabilities.ndim != 2:
        raise ValueError(
            "模型預測結果應為二維陣列，"
            f"目前形狀為：{probabilities.shape}"
        )

    if probabilities.shape[1] != len(CLASS_NAMES):
        raise ValueError(
            "模型輸出類別數與 CLASS_NAMES 不一致。"
        )

    predicted_labels = np.argmax(
        probabilities,
        axis=1,
    ).astype(np.int32)

    true_labels = np.asarray(
        true_labels
    ).squeeze().astype(np.int32)

    if len(true_labels) != len(predicted_labels):
        raise ValueError(
            "真實標籤數量與預測數量不一致："
            f"{len(true_labels)} != "
            f"{len(predicted_labels)}"
        )

    return (
        true_labels,
        predicted_labels,
        probabilities,
    )


def calculate_summary_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    keras_results: dict[str, float],
) -> pd.DataFrame:
    """
    計算整體 Accuracy、Macro 指標及
    Weighted 指標。
    """
    accuracy = accuracy_score(
        true_labels,
        predicted_labels,
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=CLASS_IDS,
        average="macro",
        zero_division=0,
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=CLASS_IDS,
        average="weighted",
        zero_division=0,
    )

    summary = pd.DataFrame(
        [
            {
                "test_samples": len(true_labels),
                "test_loss": keras_results["loss"],
                "keras_accuracy": keras_results[
                    "accuracy"
                ],
                "sklearn_accuracy": accuracy,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "macro_f1": macro_f1,
                "weighted_precision": (
                    weighted_precision
                ),
                "weighted_recall": weighted_recall,
                "weighted_f1": weighted_f1,
            }
        ]
    )

    CNN_TEST_SUMMARY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        CNN_TEST_SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"整體評估指標已儲存："
        f"{CNN_TEST_SUMMARY_PATH}"
    )

    return summary


def calculate_per_class_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
) -> pd.DataFrame:
    """
    計算每一個血球類別的：
    Precision、Recall、F1、Support。
    """
    (
        precision,
        recall,
        f1_score,
        support,
    ) = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=CLASS_IDS,
        average=None,
        zero_division=0,
    )

    metrics_dataframe = pd.DataFrame(
        {
            "class_id": CLASS_IDS,
            "class_name": CLASS_NAMES,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "support": support.astype(int),
        }
    )

    metrics_dataframe.to_csv(
        CNN_PER_CLASS_METRICS_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"各類別指標已儲存："
        f"{CNN_PER_CLASS_METRICS_PATH}"
    )

    return metrics_dataframe


def save_classification_report(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
) -> None:
    """
    儲存 scikit-learn 分類報告。
    """
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    CNN_CLASSIFICATION_REPORT_PATH.write_text(
        report,
        encoding="utf-8",
    )

    print(
        f"分類報告已儲存："
        f"{CNN_CLASSIFICATION_REPORT_PATH}"
    )

    print("\nClassification Report")
    print(report)


def save_prediction_details(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """
    儲存每張測試圖片的預測結果。

    包含：
    - 真實類別
    - 預測類別
    - 預測信心
    - 真實類別機率
    - 第一名與第二名機率差距
    - 是否預測正確
    """
    sample_indices = np.arange(
        len(true_labels)
    )

    predicted_confidence = probabilities[
        sample_indices,
        predicted_labels,
    ]

    true_class_probability = probabilities[
        sample_indices,
        true_labels,
    ]

    sorted_probabilities = np.sort(
        probabilities,
        axis=1,
    )

    probability_margin = (
        sorted_probabilities[:, -1]
        - sorted_probabilities[:, -2]
    )

    prediction_dataframe = pd.DataFrame(
        {
            "sample_index": sample_indices,
            "true_class_id": true_labels,
            "true_class_name": [
                CLASS_NAMES[class_id]
                for class_id in true_labels
            ],
            "predicted_class_id": predicted_labels,
            "predicted_class_name": [
                CLASS_NAMES[class_id]
                for class_id in predicted_labels
            ],
            "predicted_confidence": (
                predicted_confidence
            ),
            "true_class_probability": (
                true_class_probability
            ),
            "probability_margin": probability_margin,
            "is_correct": (
                true_labels == predicted_labels
            ),
        }
    )

    prediction_dataframe.to_csv(
        CNN_PREDICTIONS_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"逐筆預測結果已儲存："
        f"{CNN_PREDICTIONS_PATH}"
    )

    return prediction_dataframe


def save_confusion_matrix(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    output_path: Path,
    normalize: str | None = None,
) -> None:
    """
    儲存混淆矩陣圖片及 CSV。

    normalize=None：
        顯示實際圖片數量。

    normalize="true"：
        每一個真實類別依列正規化，
        顯示比例。
    """
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=CLASS_IDS,
        normalize=normalize,
    )

    matrix_dataframe = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    csv_path = output_path.with_suffix(".csv")

    matrix_dataframe.to_csv(
        csv_path,
        encoding="utf-8-sig",
    )

    figure, axis = plt.subplots(
        figsize=(12, 10)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )

    value_format = (
        ".2f"
        if normalize == "true"
        else "d"
    )

    display.plot(
        ax=axis,
        values_format=value_format,
        xticks_rotation=45,
        colorbar=False,
    )

    if normalize == "true":
        title = (
            "CNN Normalized Confusion Matrix"
        )
    else:
        title = "CNN Confusion Matrix"

    axis.set_title(
        title,
        fontsize=15,
        pad=16,
    )

    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")

    figure.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(f"混淆矩陣已儲存：{output_path}")
    print(f"混淆矩陣 CSV 已儲存：{csv_path}")


def save_misclassified_samples(
    test_images: np.ndarray,
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path = CNN_MISCLASSIFIED_PATH,
    max_samples: int = 12,
) -> None:
    """
    顯示預測錯誤且信心最高的影像。

    高信心錯誤通常值得優先分析，
    因為代表模型非常確定，但判斷錯誤。
    """
    wrong_indices = np.where(
        true_labels != predicted_labels
    )[0]

    if len(wrong_indices) == 0:
        print(
            "測試集中沒有錯誤分類，"
            "略過錯誤影像輸出。"
        )
        return

    wrong_confidences = probabilities[
        wrong_indices,
        predicted_labels[wrong_indices],
    ]

    confidence_order = np.argsort(
        wrong_confidences
    )[::-1]

    selected_indices = wrong_indices[
        confidence_order[:max_samples]
    ]

    number_of_images = len(selected_indices)
    number_of_columns = 4

    number_of_rows = int(
        np.ceil(
            number_of_images
            / number_of_columns
        )
    )

    figure, axes = plt.subplots(
        nrows=number_of_rows,
        ncols=number_of_columns,
        figsize=(
            16,
            4 * number_of_rows,
        ),
    )

    axes = np.atleast_1d(
        axes
    ).reshape(-1)

    for axis, sample_index in zip(
        axes,
        selected_indices,
    ):
        true_class_id = int(
            true_labels[sample_index]
        )

        predicted_class_id = int(
            predicted_labels[sample_index]
        )

        confidence = probabilities[
            sample_index,
            predicted_class_id,
        ]

        axis.imshow(
            test_images[sample_index]
        )

        axis.set_title(
            "True: "
            f"{CLASS_NAMES[true_class_id]}\n"
            "Pred: "
            f"{CLASS_NAMES[predicted_class_id]}\n"
            f"Confidence: {confidence:.2%}",
            fontsize=9,
        )

        axis.axis("off")

    for unused_axis in axes[number_of_images:]:
        unused_axis.axis("off")

    figure.suptitle(
        "Highest-confidence "
        "Misclassified Test Images",
        fontsize=16,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(
        f"錯誤分類範例已儲存：{output_path}"
    )


def print_summary_results(
    summary: pd.DataFrame,
    per_class_metrics: pd.DataFrame,
) -> None:
    """
    在終端機顯示主要評估結果。
    """
    result = summary.iloc[0]

    print("\n" + "=" * 50)
    print("CNN 測試集整體結果")
    print("=" * 50)

    print(
        f"Test Loss："
        f"{result['test_loss']:.4f}"
    )

    print(
        f"Accuracy："
        f"{result['sklearn_accuracy']:.4f}"
    )

    print(
        f"Macro Precision："
        f"{result['macro_precision']:.4f}"
    )

    print(
        f"Macro Recall："
        f"{result['macro_recall']:.4f}"
    )

    print(
        f"Macro F1："
        f"{result['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1："
        f"{result['weighted_f1']:.4f}"
    )

    print("\n各類別結果：")

    print(
        per_class_metrics.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )


def main() -> None:
    print("讀取 BloodMNIST 測試資料……")

    data_splits = load_data_splits()

    test_images, test_labels = data_splits[
        "test"
    ]

    test_dataset = build_dataset(
        images=test_images,
        labels=test_labels,
        batch_size=BATCH_SIZE,
        training=False,
        apply_augmentation=False,
    )

    print("\n載入最佳 CNN 模型……")

    model = load_best_cnn_model()

    print("\n使用 Keras 評估測試集……")

    keras_results = evaluate_keras_model(
        model,
        test_dataset,
    )

    print("\n產生測試集預測……")

    (
        true_labels,
        predicted_labels,
        probabilities,
    ) = predict_test_dataset(
        model=model,
        test_dataset=test_dataset,
        true_labels=test_labels,
    )

    summary = calculate_summary_metrics(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        keras_results=keras_results,
    )

    per_class_metrics = (
        calculate_per_class_metrics(
            true_labels=true_labels,
            predicted_labels=predicted_labels,
        )
    )

    save_classification_report(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
    )

    save_prediction_details(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        probabilities=probabilities,
    )

    save_confusion_matrix(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        output_path=CNN_CONFUSION_MATRIX_PATH,
        normalize=None,
    )

    save_confusion_matrix(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        output_path=(
            CNN_NORMALIZED_CONFUSION_MATRIX_PATH
        ),
        normalize="true",
    )

    save_misclassified_samples(
        test_images=test_images,
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        probabilities=probabilities,
    )

    print_summary_results(
        summary=summary,
        per_class_metrics=per_class_metrics,
    )

    print("\nCNN 測試集評估完成。")


if __name__ == "__main__":
    main()