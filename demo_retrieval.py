import os
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader

from source.dataset import EEGDataset
from source.models import ENIGMA

# Configuration
device = torch.device("cpu")
image_folder = "data/stimuli/images"
checkpoint_path = "train_logs/ENIGMA_sub02_multipos_1epoch/last.pth"

# Load test dataset
print("Loading test dataset...")
test_ds = EEGDataset(
    config_name="alljoined_sub02",
    subjects=["sub-02"],
    split="test"
)

loader = DataLoader(
    test_ds,
    batch_size=200,
    shuffle=False,
    num_workers=0
)

batch = next(iter(loader))

# Load trained ENIGMA model
print("Loading trained ENIGMA model...")
model = ENIGMA(
    32, 250, ["sub-02"], embed_dim=1024
).to(device)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)
checkpoint.pop("logit_scale", None)

model.load_state_dict(checkpoint)
model.eval()

# Generate EEG embeddings and compare with image embeddings
print("Calculating image similarities...")

with torch.no_grad():
    eeg = batch.eeg.to(device)
    subjects = list(batch.subject)

    eeg_embeddings = model(eeg, subjects)
    eeg_embeddings = torch.nn.functional.normalize(
        eeg_embeddings, dim=-1
    )

    image_embeddings = batch.img_vector_norm.to(device)
    image_embeddings = torch.nn.functional.normalize(
        image_embeddings, dim=-1
    )

    similarities = eeg_embeddings @ image_embeddings.T

# Select the first EEG sample
sample_index = 89
scores = similarities[sample_index]

top_values, top_indices = torch.topk(scores, k=5)

# Find actual target image
image_paths = list(batch.img_path)
target_path = os.path.join(
    image_folder,
    os.path.basename(image_paths[sample_index])
)

print("\nActual target:", os.path.basename(target_path))

ranked_indices = torch.argsort(scores, descending=True)
target_rank = (ranked_indices == sample_index).nonzero()[0].item() + 1
print("Actual target ranking:", target_rank)

# Plot EEG and retrieved images
fig, axes = plt.subplots(2, 4, figsize=(16, 9))
axes = axes.flatten()

# EEG signal visualization
eeg_signal = batch.eeg[sample_index].numpy()
axes[0].imshow(eeg_signal, aspect="auto", cmap="viridis")
axes[0].set_title("Input EEG Signal")
axes[0].set_xlabel("Time points")
axes[0].set_ylabel("EEG channels")

# Actual target
axes[1].imshow(Image.open(target_path).convert("RGB"))
axes[1].set_title("Actual Target Image")
axes[1].axis("off")

# Top-5 retrieved images
for rank, (score, index) in enumerate(
    zip(top_values.tolist(), top_indices.tolist()), start=1
):
    filename = os.path.basename(image_paths[index])
    filepath = os.path.join(image_folder, filename)

    image = Image.open(filepath).convert("RGB")

    axes[rank + 1].imshow(image)
    axes[rank + 1].set_title(
        f"Rank {rank}\nCosine similarity: {score:.4f}"
    )
    axes[rank + 1].axis("off")

axes[7].axis("off")

plt.suptitle(
    "CerebraConnect - ENIGMA EEG-to-Image Retrieval",
    fontsize=16
)
plt.tight_layout()

output_file = "ENIGMA_Top5_Retrieval_Demo.png"
plt.savefig(output_file, dpi=300, bbox_inches="tight")

print("\nDemo generated successfully!")
print("Saved:", output_file)
print("\nTop-5 retrieved images:")

for rank, (score, index) in enumerate(
    zip(top_values.tolist(), top_indices.tolist()), start=1
):
    print(
        f"Rank {rank}: "
        f"{os.path.basename(image_paths[index])} "
        f"| Similarity: {score:.4f}"
    )

plt.show()
