from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import (
    BATCH_SIZE,
    DATA_PATH,
    IMAGE_SIZE,
    INPUT_SHAPE,
    RANDOM_SEED,
)
from src.preprocessing import preprocess_image


AUTOTUNE = tf.data.AUTOTUNE


def load_data_splits(
    data_path: Path = DATA_PATH,
) -> dict[
    str,
    tuple[np.ndarray, np.ndarray],
]:
    """
    讀取 BloodMNIST 的 train、val、test。

    Returns
    -------
    dict
        {
            "train": (images, labels),
            "val": (images, labels),
            "test": (images, labels),
        }
    """
    if not data_path.exists():
        raise FileNotFoundError(
            f"找不到資料集：{data_path}\n"
            "請先執行：\n"
            "python scripts/download_and_inspect.py"
        )

    data_splits = {}

    with np.load(data_path) as dataset:
        for split_name in ["train", "val", "test"]:
            images = dataset[
                f"{split_name}_images"
            ].copy()

            labels = dataset[
                f"{split_name}_labels"
            ].squeeze().astype(np.int32)

            data_splits[split_name] = (
                images,
                labels,
            )

    return data_splits


def opencv_preprocess_numpy(
    image: np.ndarray,
) -> np.ndarray:
    """
    使用前一階段建立的 OpenCV 函式處理影像。

    流程：
    - RGB 格式統一
    - Resize
    - CLAHE
    - Normalization
    """
    processed_image = preprocess_image(
        image=image,
        target_size=IMAGE_SIZE,
        use_clahe=True,
        normalize=True,
    )

    return processed_image.astype(np.float32)


def tensorflow_opencv_preprocess(
    image: tf.Tensor,
    label: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor]:
    """
    將 NumPy/OpenCV 函式接入 tf.data。

    tf.numpy_function 會將 TensorFlow Tensor
    暫時轉成 NumPy ndarray，交給 OpenCV 處理。
    """
    processed_image = tf.numpy_function(
        func=opencv_preprocess_numpy,
        inp=[image],
        Tout=tf.float32,
    )

    # numpy_function 不會自動保留形狀，
    # 所以必須手動指定。
    processed_image.set_shape(INPUT_SHAPE)

    label = tf.cast(label, tf.int32)
    label.set_shape(())

    return processed_image, label


def build_data_augmentation(
    seed: int = RANDOM_SEED,
) -> tf.keras.Sequential:
    """
    建立資料增強模型。

    這些處理只會套用在訓練資料：
    - 水平及垂直翻轉
    - 小角度旋轉
    - 小幅度平移
    - 小幅度縮放
    - 小幅度亮度變化
    """
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.Input(
                shape=INPUT_SHAPE
            ),

            tf.keras.layers.RandomFlip(
                mode="horizontal_and_vertical",
                seed=seed,
            ),

            tf.keras.layers.RandomRotation(
                factor=0.08,
                fill_mode="reflect",
                seed=seed + 1,
            ),

            tf.keras.layers.RandomTranslation(
                height_factor=0.05,
                width_factor=0.05,
                fill_mode="reflect",
                seed=seed + 2,
            ),

            tf.keras.layers.RandomZoom(
                height_factor=(-0.10, 0.10),
                width_factor=(-0.10, 0.10),
                fill_mode="reflect",
                seed=seed + 3,
            ),

            tf.keras.layers.RandomBrightness(
                factor=0.08,
                value_range=(0.0, 1.0),
                seed=seed + 4,
            ),
        ],
        name="data_augmentation",
    )

    return data_augmentation


def build_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = BATCH_SIZE,
    training: bool = False,
    apply_augmentation: bool = False,
    seed: int = RANDOM_SEED,
) -> tf.data.Dataset:
    """
    建立 TensorFlow Dataset。

    Parameters
    ----------
    images:
        影像陣列。
    labels:
        一維整數標籤。
    batch_size:
        每個批次的影像數量。
    training:
        是否為訓練資料。
    apply_augmentation:
        是否套用隨機資料增強。
    seed:
        隨機種子。
    """
    if len(images) != len(labels):
        raise ValueError(
            "影像數量與標籤數量不一致。"
        )

    if batch_size <= 0:
        raise ValueError(
            "batch_size 必須大於 0。"
        )

    dataset = tf.data.Dataset.from_tensor_slices(
        (images, labels)
    )

    # 只有訓練資料需要打亂順序。
    if training:
        dataset = dataset.shuffle(
            buffer_size=min(
                len(images),
                2048,
            ),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    # 套用 OpenCV 固定前處理。
    dataset = dataset.map(
        tensorflow_opencv_preprocess,
        num_parallel_calls=1,
    )

    # 將單張影像組成批次。
    dataset = dataset.batch(
        batch_size,
        drop_remainder=False,
    )

    # 只有訓練集進行隨機資料增強。
    if training and apply_augmentation:
        augmentation = build_data_augmentation(
            seed=seed
        )

        dataset = dataset.map(
            lambda batch_images, batch_labels: (
                augmentation(
                    batch_images,
                    training=True,
                ),
                batch_labels,
            ),
            num_parallel_calls=AUTOTUNE,
        )

    # 預先準備下一批資料。
    dataset = dataset.prefetch(AUTOTUNE)

    return dataset


def create_all_datasets(
    batch_size: int = BATCH_SIZE,
) -> dict[str, tf.data.Dataset]:
    """
    一次建立 train、val、test 三個 Dataset。
    """
    data_splits = load_data_splits()

    train_images, train_labels = data_splits[
        "train"
    ]

    val_images, val_labels = data_splits[
        "val"
    ]

    test_images, test_labels = data_splits[
        "test"
    ]

    train_dataset = build_dataset(
        images=train_images,
        labels=train_labels,
        batch_size=batch_size,
        training=True,
        apply_augmentation=True,
    )

    validation_dataset = build_dataset(
        images=val_images,
        labels=val_labels,
        batch_size=batch_size,
        training=False,
        apply_augmentation=False,
    )

    test_dataset = build_dataset(
        images=test_images,
        labels=test_labels,
        batch_size=batch_size,
        training=False,
        apply_augmentation=False,
    )

    return {
        "train": train_dataset,
        "val": validation_dataset,
        "test": test_dataset,
    }