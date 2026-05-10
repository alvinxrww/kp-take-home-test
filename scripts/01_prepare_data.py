import os, shutil, random, yaml
from pathlib import Path
from collections import defaultdict, Counter

SEED = 42
random.seed(SEED)
BASE = Path("resources/Dataset")
OUT = Path("data")


def count_class_distribution(samples, class_names):
    """Print class distribution for imbalance analysis."""
    counter = Counter()
    for _, _, lines, _ in samples:
        for line in lines:
            cls_id = int(line.split()[0])
            counter[cls_id] += 1
    print("  Class distribution:")
    for cls_id, name in enumerate(class_names):
        print(f"    {name}: {counter.get(cls_id, 0)} annotations")
    return counter


# === THIS IS FOR PERSON DETECTION DATA ===
def prepare_person_data():
    out_dir = OUT / "person_detection"
    for split in ["train", "val"]:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    all_samples = []  # list of (image_path, label_path, remapped_lines, source_site)

    # --- Full Frame Dataset1 ---
    # original: 0=driver, 1=no_glove, 2=pallet, 3=reach_truck, 4=trolley, 5=person
    # what ill keep: 0(driver)->0(person), 5(person)->0(person).
    # what ill discard: 1,2,3,4
    d1_img = BASE / "1. Full Frame" / "Dataset1" / "images"
    d1_lbl = BASE / "1. Full Frame" / "Dataset1" / "labels"
    REMAP_D1 = {0: 0, 5: 0}  # driver and person both -> person(0)

    for lbl_file in sorted(d1_lbl.glob("*.txt")):
        img_file = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = d1_img / (lbl_file.stem + ext)
            if candidate.exists():
                img_file = candidate
                break
        if img_file is None:
            continue

        new_lines = []
        with open(lbl_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                if cls_id in REMAP_D1:
                    parts[0] = str(REMAP_D1[cls_id])
                    new_lines.append(" ".join(parts))

        if len(new_lines) == 0:
            continue

        site = "_".join(lbl_file.stem.split("_")[:2])
        all_samples.append((img_file, lbl_file, new_lines, site))

    ds1_count = len(all_samples)

    # --- Full Frame Dataset2-4 ---
    # original classes: 0=person -> 0=person (no need to remap)
    d2_img = BASE / "1. Full Frame" / "Dataset2-4 Merged" / "images"
    d2_lbl = BASE / "1. Full Frame" / "Dataset2-4 Merged" / "labels"

    for lbl_file in sorted(d2_lbl.glob("*.txt")):
        img_file = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = d2_img / (lbl_file.stem + ext)
            if candidate.exists():
                img_file = candidate
                break
        if img_file is None:
            continue

        new_lines = []
        with open(lbl_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    new_lines.append(line.strip())

        if len(new_lines) == 0:
            continue

        site = "_".join(lbl_file.stem.split("_")[:2])
        all_samples.append((img_file, lbl_file, new_lines, site))

    print(f"Person data: {ds1_count} from Dataset1, {len(all_samples) - ds1_count} from Dataset2-4")
    count_class_distribution(all_samples, ["person"])

    # split by site-stratified at 80/20
    site_groups = defaultdict(list)
    for sample in all_samples:
        site_groups[sample[3]].append(sample)

    print(f"  Sites found: {list(site_groups.keys())}")

    train_samples, val_samples = [], []
    for site, samples in site_groups.items():
        random.shuffle(samples)
        split_idx = int(len(samples) * 0.8)
        train_samples.extend(samples[:split_idx])
        val_samples.extend(samples[split_idx:])

    # write output (with dataset prefix to avoid filename collisions)
    for split_name, samples in [("train", train_samples), ("val", val_samples)]:
        for img_path, lbl_path, remapped_lines, _ in samples:
            # determine source prefix
            if "Dataset1" in str(img_path):
                prefix = "d1_"
            else:
                prefix = "d24_"

            dst_img = out_dir / "images" / split_name / (prefix + img_path.name)
            shutil.copy2(img_path, dst_img)
            dst_lbl = out_dir / "labels" / split_name / (prefix + img_path.stem + ".txt")
            with open(dst_lbl, "w") as f:
                f.write("\n".join(remapped_lines) + "\n")

    # write data.yaml
    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["person"]
    }
    with open(out_dir / "data.yaml", "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f"Person detection: {len(train_samples)} train, {len(val_samples)} val")


# === THIS IS FOR PPE DETECTION DATA ===
def prepare_ppe_data():
    out_dir = OUT / "ppe_detection"
    for split in ["train", "val"]:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    all_samples = []

    # --- Cropped Dataset1 ---
    # original: 0=bare_hand,1=bare_head,2=bare_shirt,3=hair_net,4=helmet,
    #           5=safety_glove,6=safety_vest,7=unknown_hand,8=unknown_head,9=unknown_shirt
    # what ill keep: 1->0(bare_head), 2->1(bare_shirt), 4->2(helmet), 6->3(safety_vest)
    # what ill discard: 0,3,5,7,8,9
    REMAP_C1 = {1: 0, 2: 1, 4: 2, 6: 3}

    c1_img = BASE / "2. Cropped Frame" / "Dataset1" / "images"
    c1_lbl = BASE / "2. Cropped Frame" / "Dataset1" / "labels"

    for lbl_file in sorted(c1_lbl.glob("*.txt")):
        img_file = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = c1_img / (lbl_file.stem + ext)
            if candidate.exists():
                img_file = candidate
                break
        if img_file is None:
            continue

        new_lines = []
        with open(lbl_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                if cls_id in REMAP_C1:
                    parts[0] = str(REMAP_C1[cls_id])
                    new_lines.append(" ".join(parts))

        if len(new_lines) == 0:
            continue

        site = "_".join(lbl_file.stem.split("_")[:2])
        all_samples.append((img_file, lbl_file, new_lines, site))

    ds1_count = len(all_samples)

    # --- Cropped Dataset2-4 ---
    # original: 0=bare_head,1=bare_shirt,2=helmet,3=safety_vest (already correct mapping)
    c2_img = BASE / "2. Cropped Frame" / "Dataset2-4 Merged" / "images"
    c2_lbl = BASE / "2. Cropped Frame" / "Dataset2-4 Merged" / "labels"

    for lbl_file in sorted(c2_lbl.glob("*.txt")):
        img_file = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = c2_img / (lbl_file.stem + ext)
            if candidate.exists():
                img_file = candidate
                break
        if img_file is None:
            continue

        new_lines = []
        with open(lbl_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    new_lines.append(line.strip())

        if len(new_lines) == 0:
            continue

        site = "_".join(lbl_file.stem.split("_")[:2])
        all_samples.append((img_file, lbl_file, new_lines, site))

    print(f"PPE data: {ds1_count} from Dataset1, {len(all_samples) - ds1_count} from Dataset2-4")
    count_class_distribution(all_samples, ["bare_head", "bare_shirt", "helmet", "safety_vest"])

    # split by site-stratified 80/20
    site_groups = defaultdict(list)
    for sample in all_samples:
        site_groups[sample[3]].append(sample)

    print(f"  Sites found: {list(site_groups.keys())}")

    train_samples, val_samples = [], []
    for site, samples in site_groups.items():
        random.shuffle(samples)
        split_idx = int(len(samples) * 0.8)
        train_samples.extend(samples[:split_idx])
        val_samples.extend(samples[split_idx:])

    # write output (with dataset prefix to avoid filename collisions)
    for split_name, samples in [("train", train_samples), ("val", val_samples)]:
        for img_path, lbl_path, remapped_lines, _ in samples:
            if "Dataset1" in str(img_path):
                prefix = "d1_"
            else:
                prefix = "d24_"

            dst_img = out_dir / "images" / split_name / (prefix + img_path.name)
            shutil.copy2(img_path, dst_img)
            dst_lbl = out_dir / "labels" / split_name / (prefix + img_path.stem + ".txt")
            with open(dst_lbl, "w") as f:
                f.write("\n".join(remapped_lines) + "\n")

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 4,
        "names": ["bare_head", "bare_shirt", "helmet", "safety_vest"]
    }
    with open(out_dir / "data.yaml", "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f"PPE detection: {len(train_samples)} train, {len(val_samples)} val")


if __name__ == "__main__":
    prepare_person_data()
    print()
    prepare_ppe_data()
    print("\nData preparation has been completed")
