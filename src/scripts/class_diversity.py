from collections import Counter
import os

labels_path = "data/processed/labels/train"

counter = Counter()

for file in os.listdir(labels_path):
    with open(os.path.join(labels_path, file)) as f:
        for line in f:
            cls = int(line.split()[0])
            counter[cls] += 1

print(counter)