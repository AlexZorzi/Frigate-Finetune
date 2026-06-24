#!/usr/bin/env python3
import argparse
import random
import shutil
import zipfile
from pathlib import Path


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def unpack_zip(zip_path: Path, extract_to: Path) -> Path:
    print(f"[*] Extracting {zip_path} -> {extract_to}")
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)

    for candidate in [extract_to, *extract_to.rglob("*")]:
        if candidate.is_dir() and (candidate / "images").is_dir() and (candidate / "labels").is_dir():
            print(f"[+] Found dataset root: {candidate}")
            return candidate

    raise FileNotFoundError("Could not find 'images/' and 'labels/' inside the zip.")


def read_classes(classes_file: Path) -> list[str]:
    print(f"[*] Reading classes from {classes_file}")
    classes = [c.strip() for c in classes_file.read_text().splitlines() if c.strip()]
    print(f"[+] Found {len(classes)} classes: {classes}")
    return classes


def collect_pairs(images_dir: Path, labels_dir: Path) -> tuple[list[tuple[Path, Path | None]], int, int]:
    """
    Returns (pairs, positive_count, negative_count).
    Each pair is (image_path, label_path or None).
    None means it's a negative sample (no objects).
    """
    pairs = []
    positives = 0
    negatives = 0

    for img in images_dir.iterdir():
        if img.suffix.lower() not in IMG_EXTS:
            continue
        label = labels_dir / (img.stem + ".txt")
        if label.exists() and label.stat().st_size > 0:
            pairs.append((img, label))
            positives += 1
        else:
            # Empty label file OR missing label = negative sample
            pairs.append((img, None))
            negatives += 1

    print(f"[+] Found {positives} labeled images (positives)")
    print(f"[+] Found {negatives} unlabeled images (negatives)")
    return pairs, positives, negatives


def collect_extra_negatives(negatives_dir: Path) -> list[tuple[Path, None]]:
    """Collect images from an external negatives folder."""
    if not negatives_dir.exists():
        return []

    pairs = []
    for img in negatives_dir.rglob("*"):
        if img.is_file() and img.suffix.lower() in IMG_EXTS:
            pairs.append((img, None))

    print(f"[+] Found {len(pairs)} extra negatives in {negatives_dir}")
    return pairs


def split_and_copy(
    pairs: list[tuple[Path, Path | None]],
    output_dir: Path,
    train_ratio: float,
    seed: int,
) -> tuple[int, int]:
    """
    Split positives and negatives independently to keep ratio consistent
    across train/val.
    """
    random.seed(seed)

    positives = [p for p in pairs if p[1] is not None]
    negatives = [p for p in pairs if p[1] is None]

    random.shuffle(positives)
    random.shuffle(negatives)

    pos_train = int(len(positives) * train_ratio)
    neg_train = int(len(negatives) * train_ratio)

    train_pairs = positives[:pos_train] + negatives[:neg_train]
    val_pairs = positives[pos_train:] + negatives[neg_train:]

    random.shuffle(train_pairs)
    random.shuffle(val_pairs)

    for subset, subset_pairs in [("train", train_pairs), ("val", val_pairs)]:
        img_out = output_dir / "images" / subset
        lbl_out = output_dir / "labels" / subset
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img, lbl in subset_pairs:
            # Handle name collisions from external negatives folder
            dest_img = img_out / img.name
            if dest_img.exists():
                dest_img = img_out / f"{img.stem}_neg{img.suffix}"

            shutil.copy2(img, dest_img)

            if lbl is not None:
                shutil.copy2(lbl, lbl_out / (dest_img.stem + ".txt"))
            else:
                # Create empty label file for negative sample
                (lbl_out / (dest_img.stem + ".txt")).touch()

    print(f"[+] Train: {len(train_pairs)} ({pos_train} pos + {neg_train} neg)")
    print(f"[+] Val:   {len(val_pairs)} ({len(positives) - pos_train} pos + {len(negatives) - neg_train} neg)")
    return len(train_pairs), len(val_pairs)


def write_data_yaml(output_dir: Path, classes: list[str]) -> Path:
    yaml_path = output_dir / "data.yaml"
    lines = [
        f"path: {output_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(classes)}",
        "names:",
    ]
    for i, name in enumerate(classes):
        lines.append(f"  {i}: {name}")

    yaml_path.write_text("\n".join(lines) + "\n")
    print(f"[+] Wrote {yaml_path}")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Convert Label Studio YOLO export to YOLOv9 format")
    parser.add_argument("--zip", type=Path, default=Path("dataset.zip"), help="Path to dataset.zip")
    parser.add_argument("--output", type=Path, default=Path("dataset"), help="Output dataset directory")
    parser.add_argument("--tmp", type=Path, default=Path("_extracted"), help="Temporary extraction directory")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio (default 0.8)")
    parser.add_argument("--seed", type=int, default=67, help="Random seed")
    parser.add_argument("--keep-tmp", action="store_true", help="Keep temporary extraction folder")
    parser.add_argument(
        "--negatives",
        type=Path,
        default=None,
        help="Optional folder with extra negative-sample images (no objects). "
             "All images inside will be added as negatives.",
    )
    parser.add_argument(
        "--max-negative-ratio",
        type=float,
        default=None,
        help="Cap negatives at this ratio of positives (e.g., 0.5 = max 50%% negatives). "
             "Recommended: 0.3-0.5. Default: no cap.",
    )
    args = parser.parse_args()

    if not args.zip.exists():
        raise FileNotFoundError(f"{args.zip} not found")

    if args.output.exists():
        print(f"[!] Output {args.output} already exists - removing")
        shutil.rmtree(args.output)

    # Unpack
    root = unpack_zip(args.zip, args.tmp)

    # Read classes
    classes_file = root / "classes.txt"
    if not classes_file.exists():
        raise FileNotFoundError("classes.txt not found in extracted dataset")
    classes = read_classes(classes_file)

    # Collect image/label pairs (includes negatives from the export)
    pairs, positives, negatives = collect_pairs(root / "images", root / "labels")
    if not pairs:
        raise RuntimeError("No images found")

    # Collect extra negatives from external folder
    if args.negatives:
        extra = collect_extra_negatives(args.negatives)
        pairs.extend(extra)
        negatives += len(extra)

    # Cap negatives if requested
    if args.max_negative_ratio is not None:
        max_neg = int(positives * args.max_negative_ratio)
        current_neg = [p for p in pairs if p[1] is None]
        if len(current_neg) > max_neg:
            random.seed(args.seed)
            random.shuffle(current_neg)
            kept_neg = current_neg[:max_neg]
            pairs = [p for p in pairs if p[1] is not None] + kept_neg
            print(f"[!] Capped negatives at {max_neg} ({args.max_negative_ratio*100:.0f}% of positives)")
            negatives = max_neg

    print(f"\n[=] Dataset summary:")
    print(f"    Positives: {positives}")
    print(f"    Negatives: {negatives}")
    print(f"    Ratio:     {negatives/positives*100:.1f}% negatives" if positives else "")

    # Split and copy
    split_and_copy(pairs, args.output, args.train_ratio, args.seed)

    # Write data.yaml
    write_data_yaml(args.output, classes)

    # Cleanup
    if not args.keep_tmp:
        shutil.rmtree(args.tmp)
        print(f"[+] Cleaned up {args.tmp}")

    print("\n[✓] Done!")


if __name__ == "__main__":
    main()