from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


# ---------------------------------------------------------
# 加入專案根目錄
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    FIGURE_DIR,
)
from src.data_loader import (
    build_data_augmentation,
    create_all_datasets,
    load_data_splits,
)
from src.preprocessing import preprocess_image


OUTPUT_PATH = (
    FIGURE_DIR
    / "data_augmentation_samples.png"
)


def print_raw_data_information(
    data_splits: dict,
) -> None:
    """
    顯示原始資料數量。
    """
    print("原始資料集：")

    for split_name in ["train", "val", "test"]:
        images, labels = data_splits[split_name]

        print(
            f"{split_name:>5}："
            f"images={images.shape}, "
            f"labels={labels.shape}"
        )


def inspect_dataset_batch(
    dataset_name: str,
    dataset: tf.data.Dataset,
) -> None:
    """
    讀取一個批次並檢查格式。
    """
    images, labels = next(iter(dataset))

    print(f"\n{dataset_name.upper()} 批次")
    print(f"影像形狀：{images.shape}")
    print(f"標籤形狀：{labels.shape}")
    print(f"影像型態：{images.dtype}")
    print(f"標籤型態：{labels.dtype}")
    print(
        f"像素範圍："
        f"{tf.reduce_min(images).numpy():.4f} ～ "
        f"{tf.reduce_max(images).numpy():.4f}"
    )

    assert images.shape[1:] == (
        64,
        64,
        3,
    )

    assert images.dtype == tf.float32
    assert labels.dtype == tf.int32


def check_validation_is_stable(
    validation_dataset: tf.data.Dataset,
) -> None:
    """
    驗證集不應使用隨機資料增強。

    重複建立 iterator，第一張影像應相同。
    """
    first_images, _ = next(
        iter(validation_dataset)
    )

    second_images, _ = next(
        iter(validation_dataset)
    )

    first_image = first_images[0].numpy()
    second_image = second_images[0].numpy()

    are_equal = np.allclose(
        first_image,
        second_image,
    )

    print(
        "\n驗證集重複讀取是否一致："
        f"{are_equal}"
    )

    if not are_equal:
        raise AssertionError(
            "驗證集結果不一致，"
            "可能錯誤套用了隨機資料增強。"
        )


def save_augmentation_figure(
    raw_image: np.ndarray,
    label: int,
) -> None:
    """
    將同一張影像隨機增強八次並儲存。
    """
    processed_image = preprocess_image(
        image=raw_image,
        target_size=(64, 64),
        use_clahe=True,
        normalize=True,
    )

    augmentation = build_data_augmentation()

    figure, axes = plt.subplots(
        nrows=3,
        ncols=3,
        figsize=(10, 10),
    )

    axes = axes.flat

    axes[0].imshow(processed_image)
    axes[0].set_title(
        f"Preprocessed\n{CLASS_NAMES[label]}"
    )
    axes[0].axis("off")

    for index in range(1, 9):
        input_tensor = tf.expand_dims(
            processed_image,
            axis=0,
        )

        augmented_image = augmentation(
            input_tensor,
            training=True,
        )[0].numpy()

        augmented_image = np.clip(
            augmented_image,
            0.0,
            1.0,
        )

        axes[index].imshow(augmented_image)
        axes[index].set_title(
            f"Augmented {index}"
        )
        axes[index].axis("off")

    figure.suptitle(
        "BloodMNIST Data Augmentation",
        fontsize=16,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    figure.savefig(
        OUTPUT_PATH,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(
        f"\n資料增強圖片已儲存：{OUTPUT_PATH}"
    )


def main() -> None:
    data_splits = load_data_splits()

    print_raw_data_information(data_splits)

    datasets = create_all_datasets(
        batch_size=BATCH_SIZE
    )

    inspect_dataset_batch(
        "train",
        datasets["train"],
    )

    inspect_dataset_batch(
        "val",
        datasets["val"],
    )

    inspect_dataset_batch(
        "test",
        datasets["test"],
    )

    check_validation_is_stable(
        datasets["val"]
    )

    train_images, train_labels = data_splits[
        "train"
    ]

    save_augmentation_figure(
        raw_image=train_images[0],
        label=int(train_labels[0]),
    )

    print("\nTensorFlow 資料管線測試完成。")


if __name__ == "__main__":
    main()