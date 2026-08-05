from typing import Sequence

import tensorflow as tf

from src.config import (
    INPUT_SHAPE,
    LEARNING_RATE,
    NUM_CLASSES,
)


def convolution_block(
    inputs: tf.Tensor,
    filters: int,
    dropout_rate: float,
    block_name: str,
) -> tf.Tensor:
    """
    建立一個 CNN 卷積區塊。

    結構：
    Conv2D
    → BatchNormalization
    → ReLU
    → Conv2D
    → BatchNormalization
    → ReLU
    → MaxPooling2D
    → Dropout
    """
    x = tf.keras.layers.Conv2D(
        filters=filters,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{block_name}_conv_1",
    )(inputs)

    x = tf.keras.layers.BatchNormalization(
        name=f"{block_name}_bn_1"
    )(x)

    x = tf.keras.layers.Activation(
        activation="relu",
        name=f"{block_name}_relu_1",
    )(x)

    x = tf.keras.layers.Conv2D(
        filters=filters,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{block_name}_conv_2",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name=f"{block_name}_bn_2"
    )(x)

    x = tf.keras.layers.Activation(
        activation="relu",
        name=f"{block_name}_relu_2",
    )(x)

    x = tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2),
        name=f"{block_name}_pool",
    )(x)

    x = tf.keras.layers.Dropout(
        rate=dropout_rate,
        name=f"{block_name}_dropout",
    )(x)

    return x


def build_cnn_model(
    input_shape: Sequence[int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> tf.keras.Model:
    """
    建立 BloodMNIST 八分類 CNN 模型。
    """
    if len(input_shape) != 3:
        raise ValueError(
            "input_shape 必須是"
            "（高度, 寬度, 通道數）。"
        )

    if num_classes <= 1:
        raise ValueError(
            "num_classes 必須大於 1。"
        )

    inputs = tf.keras.layers.Input(
        shape=tuple(input_shape),
        name="input_image",
    )

    x = convolution_block(
        inputs=inputs,
        filters=32,
        dropout_rate=0.10,
        block_name="block_1",
    )

    x = convolution_block(
        inputs=x,
        filters=64,
        dropout_rate=0.20,
        block_name="block_2",
    )

    x = convolution_block(
        inputs=x,
        filters=128,
        dropout_rate=0.30,
        block_name="block_3",
    )

    # 將每個特徵圖取平均。
    # 相較 Flatten，可大幅減少參數數量。
    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = tf.keras.layers.Dense(
        units=128,
        use_bias=False,
        kernel_initializer="he_normal",
        name="dense_1",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name="dense_batch_norm"
    )(x)

    x = tf.keras.layers.Activation(
        activation="relu",
        name="dense_relu",
    )(x)

    x = tf.keras.layers.Dropout(
        rate=0.40,
        name="dense_dropout",
    )(x)

    outputs = tf.keras.layers.Dense(
        units=num_classes,
        activation="softmax",
        name="class_probabilities",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="bloodmnist_cnn",
    )

    return model


def compile_cnn_model(
    model: tf.keras.Model,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """
    編譯 CNN 模型。
    """
    if learning_rate <= 0:
        raise ValueError(
            "learning_rate 必須大於 0。"
        )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    loss_function = (
        tf.keras.losses
        .SparseCategoricalCrossentropy()
    )

    model.compile(
        optimizer=optimizer,
        loss=loss_function,
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


def create_compiled_cnn_model(
    input_shape: Sequence[int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """
    建立並編譯 CNN 模型。
    """
    model = build_cnn_model(
        input_shape=input_shape,
        num_classes=num_classes,
    )

    model = compile_cnn_model(
        model=model,
        learning_rate=learning_rate,
    )

    return model