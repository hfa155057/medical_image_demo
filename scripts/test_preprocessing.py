from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------
# 將專案根目錄加入 Python 搜尋路徑
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.preprocessing import preprocess_image


# ---------------------------------------------------------
# 路徑設定
# ---------------------------------------------------------
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "bloodmnist_64.npz"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "preprocessing_comparison.png"
)


# ---------------------------------------------------------
# 類別名稱
# ---------------------------------------------------------
CLASS_NAMES = {
    0: "Basophil",
    1: "Eosinophil",
    2: "Erythroblast",
    3: "Immature granulocytes",
    4: "Lymphocyte",
    5: "Monocyte",
    6: "Neutrophil",
    7: "Platelet",
}


def load_training_data() -> tuple[
    np.ndarray,
    np.ndarray,
]:
    """
    讀取 BloodMNIST 訓練資料。
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "找不到資料集："
            f"{DATA_PATH}\n"
            "請先執行："
            "python scripts/download_and_inspect.py"
        )

    dataset = np.load(DATA_PATH)

    images = dataset["train_images"]
    labels = dataset["train_labels"].squeeze()

    return images, labels


def create_comparison_figure(
    images: np.ndarray,
    labels: np.ndarray,
) -> None:
    """
    每個類別選一張影像，顯示：
    - 原始影像
    - CLAHE 前處理影像
    """
    figure, axes = plt.subplots(
        nrows=4,
        ncols=4,
        figsize=(14, 14),
    )

    for class_id in range(8):
        matching_indices = np.where(
            labels == class_id
        )[0]

        if len(matching_indices) == 0:
            continue

        sample_index = matching_indices[0]
        original_image = images[sample_index]

        processed_image = preprocess_image(
            original_image,
            target_size=(64, 64),
            use_clahe=True,
            normalize=False,
        )

        # 每一列放兩個類別。
        row = class_id // 2

        # 每個類別使用相鄰的兩個欄位：
        # 原圖、處理後。
        column_start = (
            class_id % 2
        ) * 2

        original_axis = axes[
            row,
            column_start,
        ]

        processed_axis = axes[
            row,
            column_start + 1,
        ]

        original_axis.imshow(
            original_image
        )
        original_axis.set_title(
            f"{CLASS_NAMES[class_id]}\nOriginal",
            fontsize=10,
        )
        original_axis.axis("off")

        processed_axis.imshow(
            processed_image
        )
        processed_axis.set_title(
            f"{CLASS_NAMES[class_id]}\nCLAHE",
            fontsize=10,
        )
        processed_axis.axis("off")

    figure.suptitle(
        "BloodMNIST Preprocessing Comparison",
        fontsize=17,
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

    print(f"比較圖已儲存：{OUTPUT_PATH}")


def test_single_image(
    image: np.ndarray,
) -> None:
    """
    測試單張影像前處理後的格式。
    """
    processed_image = preprocess_image(
        image,
        target_size=(64, 64),
        use_clahe=True,
        normalize=True,
    )

    print("\n原始影像")
    print(f"形狀：{image.shape}")
    print(f"型態：{image.dtype}")
    print(
        f"像素範圍："
        f"{image.min()} ～ {image.max()}"
    )

    print("\n前處理後影像")
    print(f"形狀：{processed_image.shape}")
    print(f"型態：{processed_image.dtype}")
    print(
        f"像素範圍："
        f"{processed_image.min():.4f} ～ "
        f"{processed_image.max():.4f}"
    )

    assert processed_image.shape == (
        64,
        64,
        3,
    )

    assert processed_image.dtype == np.float32

    assert processed_image.min() >= 0.0
    assert processed_image.max() <= 1.0

    print("\n前處理格式檢查通過。")


def main() -> None:
    images, labels = load_training_data()

    test_single_image(images[0])

    create_comparison_figure(
        images,
        labels,
    )

    print("\nOpenCV 影像前處理測試完成。")


if __name__ == "__main__":
    main()