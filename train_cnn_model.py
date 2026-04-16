import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow as tf


IMAGE_SIZE = (128, 128)


def load_training_rows(csv_path: Path, min_images_per_class: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_cols = {"StockCode", "Description", "ImagePath", "Label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in training CSV: {sorted(missing)}")

    df = df.copy()
    df["ImagePath"] = df["ImagePath"].astype(str)
    df["Label"] = df["Label"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["Description"] = df["Description"].fillna("").astype(str)
    df = df[df["ImagePath"].apply(lambda p: Path(p).exists())]

    counts = df["Label"].value_counts()
    valid_labels = counts[counts >= min_images_per_class].index.tolist()
    filtered = df[df["Label"].isin(valid_labels)].copy()
    if filtered.empty:
        raise ValueError(
            "No classes meet minimum image count. Lower --min-images-per-class or scrape more images."
        )
    return filtered


def build_label_maps(df: pd.DataFrame) -> Tuple[Dict[str, int], Dict[int, str], Dict[str, str]]:
    labels = sorted(df["Label"].unique().tolist())
    label_to_index = {label: i for i, label in enumerate(labels)}
    index_to_label = {i: label for label, i in label_to_index.items()}

    class_desc_df = (
        df[["StockCode", "Description"]]
        .drop_duplicates(subset=["StockCode"], keep="first")
        .set_index("StockCode")
    )
    class_descriptions = class_desc_df["Description"].to_dict()
    return label_to_index, index_to_label, class_descriptions


def load_image_tensor(path: str, target_size: Tuple[int, int]) -> np.ndarray:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize(target_size)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr


def build_dataset(df: pd.DataFrame, label_to_index: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    x_data: List[np.ndarray] = []
    y_data: List[int] = []
    for _, row in df.iterrows():
        try:
            arr = load_image_tensor(str(row["ImagePath"]), IMAGE_SIZE)
        except Exception:
            continue
        x_data.append(arr)
        y_data.append(label_to_index[str(row["Label"])])

    if not x_data:
        raise ValueError("No valid images could be loaded for CNN training.")
    return np.stack(x_data), np.array(y_data, dtype=np.int32)


def create_cnn_model(num_classes: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(IMAGE_SIZE[1], IMAGE_SIZE[0], 3)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Train CNN model from scraped product images")
    parser.add_argument("--train-csv", default="data/CNN_Model_Train_Data.csv")
    parser.add_argument("--model-out", default="models/cnn_product_classifier.keras")
    parser.add_argument("--labels-out", default="models/cnn_label_map.json")
    parser.add_argument("--class-meta-out", default="models/cnn_class_metadata.json")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--min-images-per-class", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    csv_path = Path(args.train_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {csv_path}")

    train_df = load_training_rows(csv_path, min_images_per_class=args.min_images_per_class)
    label_to_index, index_to_label, class_descriptions = build_label_maps(train_df)
    x_data, y_data = build_dataset(train_df, label_to_index)

    x_train, x_val, y_train, y_val = train_test_split(
        x_data,
        y_data,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y_data if len(np.unique(y_data)) > 1 else None,
    )

    model = create_cnn_model(num_classes=len(label_to_index))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_out)

    labels_payload = {
        "image_size": [IMAGE_SIZE[0], IMAGE_SIZE[1]],
        "label_to_index": label_to_index,
        "index_to_label": {str(k): v for k, v in index_to_label.items()},
    }
    Path(args.labels_out).write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")

    class_meta_payload = {"class_descriptions": class_descriptions}
    Path(args.class_meta_out).write_text(json.dumps(class_meta_payload, indent=2), encoding="utf-8")

    print("CNN training complete.")
    print(f"Classes used: {len(label_to_index)}")
    print(f"Total images used: {len(x_data)}")
    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Model saved to: {model_out}")
    print(f"Label map saved to: {args.labels_out}")
    print(f"Class metadata saved to: {args.class_meta_out}")
    print(f"Epochs completed: {len(history.history.get('loss', []))}")


if __name__ == "__main__":
    main()
