
import os
import argparse
import duckdb
import torch
from tqdm import tqdm
from source.models import CLIPEncoder

METADATA_PATH = (
    "data/preprocessed_data/Alljoined-1.6M/sub-02/"
    "experiment_metadata_categories.parquet"
)

IMAGE_FOLDER = "data/stimuli/images"

FEATURE_FOLDER = (
    "data/preprocessed_data/Alljoined-1.6M/features"
)

BATCH_SIZE = 4
IMAGE_CHECKPOINT_INTERVAL = 250
TEXT_CHECKPOINT_INTERVAL = 100


def save_checkpoint(features, output_path):
    temp_path = output_path + ".tmp"
    torch.save(features, temp_path)
    os.replace(temp_path, output_path)


def load_metadata(partition):
    connection = duckdb.connect()

    images = connection.execute(
        """
        SELECT DISTINCT image_path
        FROM read_parquet(?)
        WHERE partition = ? AND dropped = false
        ORDER BY image_path
        """,
        [METADATA_PATH, partition]
    ).fetchall()

    categories = connection.execute(
        """
        SELECT DISTINCT category_name
        FROM read_parquet(?)
        WHERE partition = ? AND dropped = false
        ORDER BY category_name
        """,
        [METADATA_PATH, partition]
    ).fetchall()

    connection.close()

    return (
        [row[0] for row in images],
        [row[0] for row in categories]
    )


def generate(partition):
    os.makedirs(FEATURE_FOLDER, exist_ok=True)

    output_path = os.path.join(
        FEATURE_FOLDER,
        f"features_dict_{'train' if partition == 'stim_train' else 'test'}.pt"
    )

    image_paths, categories = load_metadata(partition)

    print("\nPartition:", partition)
    print("Unique images:", len(image_paths))
    print("Unique categories:", len(categories))

    if os.path.exists(output_path):
        print("\nExisting checkpoint found. Resuming...")
        features = torch.load(
            output_path,
            map_location="cpu",
            weights_only=False
        )
    else:
        features = {
            "image": {},
            "text": {}
        }

    encoder = CLIPEncoder(
        batch_size=BATCH_SIZE,
        device="cpu"
    )

    # Generate text embeddings
    print("\nGenerating category embeddings...")

    pending_categories = [
        category for category in categories
        if category not in features["text"]
    ]

    for start in tqdm(
        range(0, len(pending_categories), TEXT_CHECKPOINT_INTERVAL)
    ):
        batch = pending_categories[
            start:start + TEXT_CHECKPOINT_INTERVAL
        ]

        embeddings = encoder.encode_text(batch)

        for category, embedding in zip(batch, embeddings):
            features["text"][category] = embedding.cpu()

        save_checkpoint(features, output_path)

    print("Text embeddings completed:", len(features["text"]))

    # Generate image embeddings
    print("\nGenerating image embeddings...")

    pending_paths = [
        path for path in image_paths
        if path not in features["image"]
    ]

    for start in tqdm(
        range(0, len(pending_paths), BATCH_SIZE)
    ):
        batch = pending_paths[start:start + BATCH_SIZE]

        local_paths = [
            os.path.join(IMAGE_FOLDER, os.path.basename(path))
            for path in batch
        ]

        for local_path in local_paths:
            if not os.path.isfile(local_path):
                raise FileNotFoundError(
                    "Missing image: " + local_path
                )

        embeddings = encoder.encode_image(local_paths)

        for original_path, embedding in zip(batch, embeddings):
            features["image"][original_path] = embedding.cpu()

        completed = start + len(batch)

        if completed % IMAGE_CHECKPOINT_INTERVAL < BATCH_SIZE:
            save_checkpoint(features, output_path)

    # Final save
    save_checkpoint(features, output_path)

    print("\nFEATURE GENERATION COMPLETED")
    print("Partition:", partition)
    print("Images:", len(features["image"]))
    print("Categories:", len(features["text"]))
    print("Output:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--partition",
        choices=["stim_train", "stim_test"],
        required=True
    )

    args = parser.parse_args()

    generate(args.partition)
