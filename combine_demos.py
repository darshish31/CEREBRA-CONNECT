import matplotlib.pyplot as plt
from PIL import Image

samples = [
    ("Sample 31", "ENIGMA_Sample_31.png"),
    ("Sample 89", "ENIGMA_Sample_89.png")
]

fig, axes = plt.subplots(2, 1, figsize=(16, 18))

for ax, (title, filename) in zip(axes, samples):
    img = Image.open(filename).convert("RGB")
    ax.imshow(img)
    ax.set_title(title, fontsize=18, fontweight="bold")
    ax.axis("off")

plt.suptitle(
    "CerebraConnect - ENIGMA EEG-to-Image Retrieval",
    fontsize=22
)

plt.tight_layout()
plt.savefig("ENIGMA_Combined_Demo.png", dpi=300, bbox_inches="tight")
plt.show()

print("Combined comparison saved successfully!")