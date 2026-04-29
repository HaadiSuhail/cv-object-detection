import os
import shutil
import xml.etree.ElementTree as ET
from PIL import Image
from tqdm import tqdm

# =====================
# CONFIG
# =====================
VOC_ROOT = "data/raw/VOC2012_train_val/VOC2012_train_val"
OUTPUT_ROOT = "data/processed"

CLASSES = ["person", "car", "dog"]

# =====================
# PATHS
# =====================
ANNOTATIONS = os.path.join(VOC_ROOT, "Annotations")
IMAGES = os.path.join(VOC_ROOT, "JPEGImages")
SPLITS = os.path.join(VOC_ROOT, "ImageSets", "Main")

# =====================
# CREATE DIRS
# =====================
for split in ["train", "val"]:
    os.makedirs(os.path.join(OUTPUT_ROOT, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_ROOT, "labels", split), exist_ok=True)

# =====================
# HELPER FUNCTIONS
# =====================
def convert_box(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]

    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]

    return x * dw, y * dh, w * dw, h * dh


def process_split(split_name):
    split_file = os.path.join(SPLITS, f"{split_name}.txt")

    with open(split_file) as f:
        image_ids = f.read().strip().split()

    print(f"Processing {split_name}: {len(image_ids)} images")

    for image_id in tqdm(image_ids):
        img_path = os.path.join(IMAGES, f"{image_id}.jpg")
        xml_path = os.path.join(ANNOTATIONS, f"{image_id}.xml")

        # Copy image
        out_img_path = os.path.join(OUTPUT_ROOT, "images", split_name, f"{image_id}.jpg")
        shutil.copy(img_path, out_img_path)

        # Convert annotation
        tree = ET.parse(xml_path)
        root = tree.getroot()

        img = Image.open(img_path)
        w, h = img.size

        out_label_path = os.path.join(OUTPUT_ROOT, "labels", split_name, f"{image_id}.txt")

        with open(out_label_path, "w") as out_file:
            for obj in root.iter("object"):
                cls = obj.find("name").text

                if cls not in CLASSES:
                    continue

                cls_id = CLASSES.index(cls)

                xmlbox = obj.find("bndbox")
                b = (
                    float(xmlbox.find("xmin").text),
                    float(xmlbox.find("xmax").text),
                    float(xmlbox.find("ymin").text),
                    float(xmlbox.find("ymax").text),
                )

                bb = convert_box((w, h), b)

                out_file.write(f"{cls_id} {' '.join(map(str, bb))}\n")


# =====================
# RUN
# =====================
process_split("train")
process_split("val")

print("✅ Dataset build complete.")