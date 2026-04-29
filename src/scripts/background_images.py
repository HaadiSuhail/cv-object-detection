import os

labels_path = "data/processed/labels/train"

total = 0
background = 0

for file in os.listdir(labels_path):
    total += 1
    with open(os.path.join(labels_path, file)) as f:
        if len(f.readlines()) == 0:
            background += 1

print(f"Total images: {total}")
print(f"Background images: {background}")
print(f"Percentage: {background/total:.2%}")