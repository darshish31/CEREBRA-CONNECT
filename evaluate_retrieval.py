
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from source.dataset import EEGDataset
from source.models import ENIGMA

device = torch.device("cpu")

print("Loading test dataset...")

test_ds = EEGDataset(
    config_name="alljoined_sub02",
    subjects=["sub-02"],
    split="test"
)

test_loader = DataLoader(
    test_ds,
    batch_size=200,
    shuffle=False,
    num_workers=0
)

print("Loading trained model...")

model = ENIGMA(
    32,
    250,
    ["sub-02"],
    embed_dim=1024
).to(device)

checkpoint = torch.load(
    "train_logs/ENIGMA_sub02_multipos_1epoch/last.pth",
    map_location=device,
    weights_only=True
)

checkpoint.pop("logit_scale", None)
model.load_state_dict(checkpoint)
model.eval()

print("Extracting test batch...")

batch = next(iter(test_loader))

eeg = batch.eeg.to(device)
subjects = list(batch.subject)
image_features = F.normalize(
    batch.img_vector_norm.to(device),
    dim=-1
)

img_paths = list(batch.img_path)

print("Number of EEG samples:", len(eeg))
print("Number of image embeddings:", len(image_features))
print("Unique image paths:", len(set(img_paths)))

if len(set(img_paths)) != len(img_paths):
    raise ValueError(
        "Duplicate image paths found. Cannot use diagonal targets safely."
    )

if len(eeg) != len(image_features):
    raise ValueError("EEG and image embedding counts do not match.")

print("Generating EEG embeddings...")

with torch.no_grad():
    eeg_embeddings = model(eeg, subjects)
    eeg_embeddings = F.normalize(eeg_embeddings, dim=-1)

print("Calculating cosine similarity...")

similarity = eeg_embeddings @ image_features.T

rankings = similarity.argsort(dim=1, descending=True)

targets = torch.arange(len(eeg), device=device)

print("\n========== RETRIEVAL RESULTS ==========")

for k in [1, 5, 10]:
    top_k = rankings[:, :k]
    correct = (top_k == targets.unsqueeze(1)).any(dim=1)
    recall = correct.float().mean().item() * 100

    print(f"Recall@{k}: {recall:.2f}%")

print("\nRetrieval evaluation completed.")
