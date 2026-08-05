from typing import Tuple

import cv2
import numpy as np


def convert_to_uint8(image: np.ndarray) -> np.ndarray:
    """
    將影像轉成 uint8，像素範圍為 0～255。

    支援：
    - uint8：直接使用
    - float 且範圍為 0～1：乘以 255
    - 其他數值型態：限制在 0～255
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image 必須是 NumPy ndarray。")

    if image.size == 0:
        raise ValueError("影像內容不可為空。")

    if image.dtype == np.uint8:
        return image.copy()

    image = image.astype(np.float32)

    if image.max() <= 1.0:
        image = image * 255.0

    image = np.clip(image, 0, 255)

    return image.astype(np.uint8)


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """
    將影像統一轉成 RGB 三通道格式。

    支援：
    - 灰階影像：(H, W)
    - 單通道影像：(H, W, 1)
    - RGB 影像：(H, W, 3)
    - RGBA 影像：(H, W, 4)
    """
    image = convert_to_uint8(image)

    if image.ndim == 2:
        return cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB,
        )

    if image.ndim != 3:
        raise ValueError(
            f"不支援的影像形狀：{image.shape}"
        )

    channels = image.shape[2]

    if channels == 1:
        return cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB,
        )

    if channels == 3:
        return image

    if channels == 4:
        return cv2.cvtColor(
            image,
            cv2.COLOR_RGBA2RGB,
        )

    raise ValueError(
        f"不支援的影像通道數：{channels}"
    )


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (64, 64),
) -> np.ndarray:
    """
    將影像大小統一。

    Parameters
    ----------
    image:
        輸入影像，格式為 NumPy ndarray。
    target_size:
        目標大小，格式為：
        (高度, 寬度)

    Returns
    -------
    np.ndarray
        調整後的 RGB 影像。
    """
    if len(target_size) != 2:
        raise ValueError(
            "target_size 必須是 (高度, 寬度)。"
        )

    target_height, target_width = target_size

    if target_height <= 0 or target_width <= 0:
        raise ValueError(
            "影像高度與寬度必須大於 0。"
        )

    image = ensure_rgb(image)

    original_height, original_width = image.shape[:2]

    original_area = original_height * original_width
    target_area = target_height * target_width

    # 縮小影像時使用 INTER_AREA，通常較不易失真。
    if original_area > target_area:
        interpolation = cv2.INTER_AREA

    # 放大影像時使用 INTER_CUBIC，通常較平滑。
    else:
        interpolation = cv2.INTER_CUBIC

    resized_image = cv2.resize(
        image,
        dsize=(target_width, target_height),
        interpolation=interpolation,
    )

    return resized_image


def apply_clahe_rgb(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (4, 4),
) -> np.ndarray:
    """
    使用 CLAHE 增強 RGB 影像的局部對比。

    執行流程：
    1. RGB 轉成 LAB
    2. 只增強 L 亮度通道
    3. 合併 LAB 通道
    4. LAB 轉回 RGB

    只調整亮度通道，能減少直接修改 RGB
    三個通道造成的顏色偏移。
    """
    if clip_limit <= 0:
        raise ValueError(
            "clip_limit 必須大於 0。"
        )

    image = ensure_rgb(image)

    lab_image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB,
    )

    lightness, channel_a, channel_b = cv2.split(
        lab_image
    )

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )

    enhanced_lightness = clahe.apply(lightness)

    enhanced_lab = cv2.merge(
        (
            enhanced_lightness,
            channel_a,
            channel_b,
        )
    )

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB,
    )

    return enhanced_rgb


def normalize_image(
    image: np.ndarray,
) -> np.ndarray:
    """
    將影像像素從 0～255 正規化為 0～1。

    輸出資料型態為 float32。
    """
    image = convert_to_uint8(image)

    normalized_image = (
        image.astype(np.float32) / 255.0
    )

    return normalized_image


def preprocess_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (64, 64),
    use_clahe: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """
    執行完整影像前處理流程。

    Parameters
    ----------
    image:
        原始影像。
    target_size:
        模型需要的影像大小，格式為
        (高度, 寬度)。
    use_clahe:
        是否使用 CLAHE 增強局部對比。
    normalize:
        是否將像素正規化成 0～1。

    Returns
    -------
    np.ndarray
        完成前處理的影像。
    """
    processed_image = ensure_rgb(image)

    processed_image = resize_image(
        processed_image,
        target_size=target_size,
    )

    if use_clahe:
        processed_image = apply_clahe_rgb(
            processed_image,
            clip_limit=2.0,
            tile_grid_size=(4, 4),
        )

    if normalize:
        processed_image = normalize_image(
            processed_image
        )

    return processed_image