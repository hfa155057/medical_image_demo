from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import (
    BATCH_SIZE,
    BEST_CNN_MODEL_PATH,
    CNN_CURVE_PATH,
    CNN_HISTORY_PATH,
    CNN_SUMMARY_PATH,
    EPOCHS,
    FINAL_CNN_MODEL_PATH,
    LEARNING_RATE,
    RANDOM_SEED,
)
from src.data_loader import create_all_datasets
from src.model import create_compiled_cnn_model


def set_random_seeds(
    seed: int = RANDOM_SEED,
) -> None:
    """
    設定 Python、NumPy 及 TensorFlow
    使用的隨機種子。
    """
    np.random.seed(seed)

    tf.keras.utils.set_random_seed(seed)


def save_model_summary(
    model: tf.keras.Model,
    output_path: Path = CNN_SUMMARY_PATH,
) -> None:
    """
    將 model.summary() 儲存成文字檔。
    """
    summary_lines = []

    model.summary(
        print_fn=summary_lines.append
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print(f"模型結構已儲存：{output_path}")


def create_callbacks() -> list[
    tf.keras.callbacks.Callback
]:
    """
    建立 CNN 訓練使用的 callbacks。
    """
    BEST_CNN_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    CNN_HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    callbacks = [
        # 驗證損失最低時儲存完整模型。
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_CNN_MODEL_PATH),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),

        # 驗證損失長時間未改善時停止。
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=8,
            min_delta=0.0001,
            restore_best_weights=True,
            verbose=1,
        ),

        # 驗證損失停滯時降低學習率。
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=3,
            min_delta=0.0001,
            min_lr=0.000001,
            verbose=1,
        ),

        # 遇到 NaN 或無限大損失時停止。
        tf.keras.callbacks.TerminateOnNaN(),
    ]

    return callbacks


def save_training_history(
    history: tf.keras.callbacks.History,
    output_path: Path = CNN_HISTORY_PATH,
) -> pd.DataFrame:
    """
    將每個 epoch 的訓練結果儲存成 CSV。
    """
    history_dataframe = pd.DataFrame(
        history.history
    )

    history_dataframe.index = (
        history_dataframe.index + 1
    )

    history_dataframe.index.name = "epoch"

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_dataframe.to_csv(
        output_path,
        encoding="utf-8-sig",
    )

    print(f"訓練紀錄已儲存：{output_path}")

    return history_dataframe


def save_training_curves(
    history_dataframe: pd.DataFrame,
    output_path: Path = CNN_CURVE_PATH,
) -> None:
    """
    儲存 Loss 與 Accuracy 訓練曲線。
    """
    epochs = history_dataframe.index

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(13, 5),
    )

    # Loss
    axes[0].plot(
        epochs,
        history_dataframe["loss"],
        label="Train Loss",
    )

    axes[0].plot(
        epochs,
        history_dataframe["val_loss"],
        label="Validation Loss",
    )

    axes[0].set_title("CNN Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(
        epochs,
        history_dataframe["accuracy"],
        label="Train Accuracy",
    )

    axes[1].plot(
        epochs,
        history_dataframe["val_accuracy"],
        label="Validation Accuracy",
    )

    axes[1].set_title("CNN Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    figure.suptitle(
        "BloodMNIST CNN Training History",
        fontsize=15,
    )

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

    print(f"訓練曲線已儲存：{output_path}")


def evaluate_best_model_on_validation(
    validation_dataset: tf.data.Dataset,
) -> None:
    """
    載入最佳模型並在驗證集上評估。

    此階段不使用 test set，
    避免過早查看最終測試結果。
    """
    if not BEST_CNN_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"找不到最佳模型："
            f"{BEST_CNN_MODEL_PATH}"
        )

    best_model = tf.keras.models.load_model(
        BEST_CNN_MODEL_PATH
    )

    validation_loss, validation_accuracy = (
        best_model.evaluate(
            validation_dataset,
            verbose=1,
        )
    )

    print("\n最佳 CNN 驗證結果")
    print(
        f"Validation Loss："
        f"{validation_loss:.4f}"
    )
    print(
        f"Validation Accuracy："
        f"{validation_accuracy:.4f}"
    )


def main() -> None:
    print("設定隨機種子……")
    set_random_seeds()

    print("\n建立 TensorFlow Dataset……")
    datasets = create_all_datasets(
        batch_size=BATCH_SIZE
    )

    train_dataset = datasets["train"]
    validation_dataset = datasets["val"]

    print("\n建立 CNN 模型……")
    model = create_compiled_cnn_model(
        learning_rate=LEARNING_RATE
    )

    model.summary()

    save_model_summary(model)

    callbacks = create_callbacks()

    print("\n開始訓練 CNN……")

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # 儲存訓練結束時記憶體中的模型。
    # 若 EarlyStopping 有觸發，此模型會恢復成
    # val_loss 最佳 epoch 的權重。
    model.save(FINAL_CNN_MODEL_PATH)

    print(
        f"\n最終 CNN 已儲存："
        f"{FINAL_CNN_MODEL_PATH}"
    )

    history_dataframe = save_training_history(
        history
    )

    save_training_curves(
        history_dataframe
    )

    evaluate_best_model_on_validation(
        validation_dataset
    )

    print("\nCNN 訓練階段完成。")


if __name__ == "__main__":
    main()