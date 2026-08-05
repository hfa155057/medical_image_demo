from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests


# ---------------------------------------------------------
# 路徑設定
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "bloodmnist_64.npz"

# MedMNIST 官方 Zenodo 資料
DATA_URL = (
    "https://zenodo.org/records/10519652/files/"
    "bloodmnist_64.npz?download=1"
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


def download_file(url: str, output_path: Path) -> None:
    """
    從指定網址下載資料集。

    Parameters
    ----------
    url:
        資料下載網址。
    output_path:
        下載後的儲存位置。
    """
    if output_path.exists():
        print(f"資料已存在，略過下載：{output_path}")
        return

    print("開始下載 BloodMNIST 64×64 資料集……")

    try:
        with requests.get(
            url,
            stream=True,
            timeout=120,
        ) as response:
            response.raise_for_status()

            total_size = int(
                response.headers.get("content-length", 0)
            )
            downloaded_size = 0

            with output_path.open("wb") as file:
                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if not chunk:
                        continue

                    file.write(chunk)
                    downloaded_size += len(chunk)

                    if total_size > 0:
                        progress = (
                            downloaded_size / total_size * 100
                        )
                        print(
                            f"\r下載進度：{progress:6.2f}%",
                            end="",
                        )

        print(f"\n下載完成：{output_path}")

    except requests.RequestException as error:
        if output_path.exists():
            output_path.unlink()

        raise RuntimeError(
            f"下載資料失敗：{error}"
        ) from error


def print_dataset_information(dataset: np.lib.npyio.NpzFile) -> None:
    """
    顯示訓練、驗證及測試資料的形狀。
    """
    print("\n資料集包含的欄位：")
    print(dataset.files)

    split_names = ["train", "val", "test"]

    for split_name in split_names:
        images = dataset[f"{split_name}_images"]
        labels = dataset[f"{split_name}_labels"].squeeze()

        print(f"\n{split_name.upper()} SET")
        print(f"影像形狀：{images.shape}")
        print(f"標籤形狀：{labels.shape}")
        print(f"像素型態：{images.dtype}")
        print(
            f"像素範圍：{images.min()} ～ {images.max()}"
        )


def create_class_distribution(
    labels: np.ndarray,
) -> pd.DataFrame:
    """
    計算各類別的樣本數。
    """
    labels = labels.squeeze()

    unique_labels, counts = np.unique(
        labels,
        return_counts=True,
    )

    records = []

    for class_id, count in zip(unique_labels, counts):
        records.append(
            {
                "class_id": int(class_id),
                "class_name": CLASS_NAMES[int(class_id)],
                "sample_count": int(count),
            }
        )

    return pd.DataFrame(records)


def save_class_sample_figure(
    images: np.ndarray,
    labels: np.ndarray,
) -> None:
    """
    每個類別各顯示一張範例圖片。
    """
    labels = labels.squeeze()

    figure, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(14, 7),
    )

    for class_id, axis in enumerate(axes.flat):
        matching_indices = np.where(
            labels == class_id
        )[0]

        if len(matching_indices) == 0:
            axis.axis("off")
            continue

        sample_index = matching_indices[0]
        sample_image = images[sample_index]

        axis.imshow(sample_image)
        axis.set_title(
            f"{class_id}: {CLASS_NAMES[class_id]}",
            fontsize=10,
        )
        axis.axis("off")

    figure.suptitle(
        "BloodMNIST Class Samples",
        fontsize=16,
    )
    figure.tight_layout()

    output_path = (
        FIGURE_DIR / "bloodmnist_class_samples.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(f"\n類別範例圖已儲存：{output_path}")


def main() -> None:
    download_file(DATA_URL, DATA_PATH)

    dataset = np.load(DATA_PATH)

    print_dataset_information(dataset)

    train_images = dataset["train_images"]
    train_labels = dataset["train_labels"].squeeze()

    distribution = create_class_distribution(
        train_labels
    )

    print("\n訓練集類別分布：")
    print(distribution.to_string(index=False))

    distribution_path = (
        FIGURE_DIR / "train_class_distribution.csv"
    )

    distribution.to_csv(
        distribution_path,
        index=False,
        encoding="utf-8-sig",
    )

    save_class_sample_figure(
        train_images,
        train_labels,
    )

    print("\n資料集檢查完成。")


if __name__ == "__main__":
    main()