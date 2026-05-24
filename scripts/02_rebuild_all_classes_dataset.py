from pathlib import Path
import argparse
import json
import random
import shutil
import yaml

import cv2
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

IGNORE_CLASSES = {
    "dataset-classes-vehicle-lane-divider",
    "0",
    "4",
}

VEHICLE_CLASS = "vehicle"


# OpenCV uses BGR, not RGB.
CLASS_COLORS = {
    "dashed-white": (255, 0, 255),
    "dashed-yellow": (255, 140, 20),
    "double-solid-white": (70, 95, 160),
    "main-lane": (0, 255, 200),
    "other-lane": (255, 40, 140),
    "solid-white": (0, 105, 140),
    "solid-yellow": (0, 255, 255),
    "turn-lane": (0, 128, 255),
    "vehicle": (210, 255, 0),
}

DRAW_PRIORITY = {
    "other-lane": 10,
    "main-lane": 20,
    "turn-lane": 30,
    "dashed-white": 40,
    "dashed-yellow": 40,
    "double-solid-white": 40,
    "solid-white": 40,
    "solid-yellow": 40,
    "vehicle": 100,
}


def find_annotation_file(src_root: Path):
    candidates = [
        src_root / "train" / "_annotations.coco.json",
        src_root / "_annotations.coco.json",
    ]

    for p in candidates:
        if p.exists():
            return p

    found = list(src_root.rglob("_annotations.coco.json"))

    if found:
        return found[0]

    raise FileNotFoundError("Không tìm thấy _annotations.coco.json")


def find_image(src_root: Path, file_name: str):
    name = Path(file_name).name

    candidates = [
        src_root / "train" / file_name,
        src_root / "train" / name,
        src_root / file_name,
        src_root / name,
    ]

    for p in candidates:
        if p.exists() and p.suffix.lower() in IMG_EXTS:
            return p

    found = list(src_root.rglob(name))
    for p in found:
        if p.suffix.lower() in IMG_EXTS:
            return p

    return None


def clamp01(v):
    return max(0.0, min(1.0, float(v)))


def extract_polygons(segmentation):
    if not isinstance(segmentation, list):
        return []

    polygons = []

    for poly in segmentation:
        if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0:
            polygons.append(poly)

    return polygons


def coco_poly_to_yolo_line(class_id, poly, img_w, img_h):
    coords = []

    for i in range(0, len(poly), 2):
        x = clamp01(poly[i] / img_w)
        y = clamp01(poly[i + 1] / img_h)

        coords.append(f"{x:.6f}")
        coords.append(f"{y:.6f}")

    if len(coords) < 6:
        return None

    return f"{class_id} " + " ".join(coords)


def read_vehicle_smooth_labels(vehicle_label_path: Path, vehicle_class_id: int):
    """
    Dataset vehicle smooth có class 0 = vehicle.
    Khi ghép vào dataset full, đổi class 0 thành class_id vehicle trong class final.
    """
    if not vehicle_label_path.exists():
        return []

    result = []

    with open(vehicle_label_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    for line in lines:
        parts = line.split()

        # YOLO segmentation: class + at least 3 points = 7 values minimum
        if len(parts) < 7:
            continue

        coords = parts[1:]
        result.append(f"{vehicle_class_id} " + " ".join(coords))

    return result


def build_vehicle_label_index(vehicle_root: Path):
    """
    Tìm label vehicle smooth theo stem ảnh.
    Ví dụ: image_001.jpg -> image_001.txt
    """
    index = {}

    for split in ["train", "val", "test"]:
        lbl_dir = vehicle_root / "labels" / split

        if not lbl_dir.exists():
            continue

        for p in lbl_dir.glob("*.txt"):
            index[p.stem] = p

    return index


def split_all_images(images, val_ratio, test_ratio, seed):
    random.seed(seed)

    images = list(images)
    random.shuffle(images)

    n = len(images)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)

    return {
        "test": images[:n_test],
        "val": images[n_test:n_test + n_val],
        "train": images[n_test + n_val:],
    }


def parse_yolo_line_to_points(line, img_w, img_h):
    parts = line.split()

    if len(parts) < 7:
        return None, None

    try:
        class_id = int(float(parts[0]))
        vals = [float(x) for x in parts[1:]]
    except ValueError:
        return None, None

    if len(vals) < 6 or len(vals) % 2 != 0:
        return None, None

    pts = []

    for i in range(0, len(vals), 2):
        x = int(round(vals[i] * img_w))
        y = int(round(vals[i + 1] * img_h))
        pts.append([x, y])

    if len(pts) < 3:
        return None, None

    return class_id, np.array(pts, dtype=np.int32)


def draw_preview(image_path, yolo_lines, class_names, out_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return False

    overlay = image.copy()
    img = image.copy()
    h, w = image.shape[:2]

    parsed = []

    for line in yolo_lines:
        cls_id, pts = parse_yolo_line_to_points(line, w, h)

        if pts is None:
            continue

        if cls_id < 0 or cls_id >= len(class_names):
            continue

        name = class_names[cls_id]
        parsed.append((DRAW_PRIORITY.get(name, 50), name, pts))

    parsed.sort(key=lambda x: x[0])

    for _, name, pts in parsed:
        color = CLASS_COLORS.get(name, (0, 255, 0))
        arr = pts.reshape(-1, 1, 2)

        cv2.fillPoly(overlay, [arr], color=color)
        cv2.polylines(img, [arr], isClosed=True, color=color, thickness=2)

    result = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), result)

    return True


def count_dataset_images(out_root: Path):
    total = 0

    for split in ["train", "val", "test"]:
        img_dir = out_root / "images" / split

        if not img_dir.exists():
            print(f"{split}: 0")
            continue

        n = sum(
            1 for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        )

        print(f"{split}: {n}")
        total += n

    print(f"total: {total}")

    return total


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--src", required=True, help="COCO dataset gốc")
    parser.add_argument("--vehicle", required=True, help="Dataset vehicle smooth")
    parser.add_argument("--out", required=True, help="Output all-class dataset full")
    parser.add_argument("--overwrite", type=int, default=0)

    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", type=int, default=500)

    args = parser.parse_args()

    src_root = Path(args.src).resolve()
    vehicle_root = Path(args.vehicle).resolve()
    out_root = Path(args.out).resolve()

    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)

    ann_path = find_annotation_file(src_root)

    print(f"COCO annotation: {ann_path}")
    print(f"Vehicle smooth:  {vehicle_root}")
    print(f"Output:          {out_root}")

    if not vehicle_root.exists():
        raise FileNotFoundError(
            f"Không tìm thấy vehicle smooth dataset: {vehicle_root}"
        )

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = sorted(coco["categories"], key=lambda x: x["id"])
    cat_id_to_name = {cat["id"]: cat["name"] for cat in categories}

    print("\nClass COCO gốc:")
    for cat in categories:
        print(f"id={cat['id']} | name={cat['name']}")

    # Giữ toàn bộ class thật trong COCO gốc, bỏ class rác.
    # Đưa vehicle xuống cuối cùng đúng yêu cầu trước đó.
    non_vehicle_classes = []
    for cat in categories:
        name = cat["name"]

        if name in IGNORE_CLASSES:
            continue

        if name == VEHICLE_CLASS:
            continue

        if name not in non_vehicle_classes:
            non_vehicle_classes.append(name)

    final_classes = non_vehicle_classes + [VEHICLE_CLASS]

    class_to_id = {name: i for i, name in enumerate(final_classes)}
    vehicle_class_id = class_to_id[VEHICLE_CLASS]

    print("\nClass final upload Roboflow:")
    for i, name in enumerate(final_classes):
        print(f"{i}: {name}")

    anns_by_image = {}

    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    vehicle_label_index = build_vehicle_label_index(vehicle_root)

    print(f"\nVehicle smooth labels found: {len(vehicle_label_index)}")

    split_dict = split_all_images(
        coco["images"],
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    for split in ["train", "val", "test"]:
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    preview_dir = out_root / "preview_all"
    preview_dir.mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    missing_images = 0
    empty_labels = 0
    used_vehicle_smooth = 0
    fallback_vehicle_old = 0
    preview_done = 0

    for split, image_list in split_dict.items():
        for img in image_list:
            image_id = img["id"]
            file_name = img["file_name"]
            stem = Path(file_name).stem

            img_path = find_image(src_root, file_name)

            if img_path is None:
                missing_images += 1
                continue

            image = cv2.imread(str(img_path))

            if image is None:
                missing_images += 1
                continue

            img_h, img_w = image.shape[:2]

            yolo_lines = []
            old_vehicle_lines = []

            # 1. Lấy toàn bộ class khác vehicle từ COCO gốc
            # 2. Bỏ class rác
            # 3. Lưu vehicle cũ để fallback nếu không có vehicle smooth
            for ann in anns_by_image.get(image_id, []):
                old_cat_id = ann.get("category_id")
                name = cat_id_to_name.get(old_cat_id)

                if name is None:
                    continue

                if name in IGNORE_CLASSES:
                    continue

                polygons = extract_polygons(ann.get("segmentation", []))

                if not polygons:
                    continue

                if name == VEHICLE_CLASS:
                    for poly in polygons:
                        line = coco_poly_to_yolo_line(
                            class_id=vehicle_class_id,
                            poly=poly,
                            img_w=img_w,
                            img_h=img_h,
                        )
                        if line:
                            old_vehicle_lines.append(line)
                    continue

                if name not in class_to_id:
                    continue

                new_class_id = class_to_id[name]

                for poly in polygons:
                    line = coco_poly_to_yolo_line(
                        class_id=new_class_id,
                        poly=poly,
                        img_w=img_w,
                        img_h=img_h,
                    )

                    if line:
                        yolo_lines.append(line)

            # 4. Thay vehicle cũ bằng vehicle smooth nếu có
            vehicle_label_path = vehicle_label_index.get(stem)

            if vehicle_label_path is not None:
                vehicle_lines = read_vehicle_smooth_labels(
                    vehicle_label_path=vehicle_label_path,
                    vehicle_class_id=vehicle_class_id,
                )

                if vehicle_lines:
                    yolo_lines.extend(vehicle_lines)
                    used_vehicle_smooth += 1
                elif old_vehicle_lines:
                    yolo_lines.extend(old_vehicle_lines)
                    fallback_vehicle_old += 1

            else:
                if old_vehicle_lines:
                    yolo_lines.extend(old_vehicle_lines)
                    fallback_vehicle_old += 1

            if not yolo_lines:
                empty_labels += 1

            dst_img = out_root / "images" / split / Path(img_path).name
            dst_lbl = out_root / "labels" / split / f"{stem}.txt"

            shutil.copy2(img_path, dst_img)

            with open(dst_lbl, "w", encoding="utf-8") as f:
                if yolo_lines:
                    f.write("\n".join(yolo_lines) + "\n")
                else:
                    f.write("")

            if preview_done < args.preview:
                ok = draw_preview(
                    image_path=img_path,
                    yolo_lines=yolo_lines,
                    class_names=final_classes,
                    out_path=preview_dir / f"{preview_done:04d}_{Path(img_path).name}",
                )

                if ok:
                    preview_done += 1

            counts[split] += 1

    yaml_data = {
        "path": str(out_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(final_classes),
        "names": final_classes,
    }

    with open(out_root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_data, f, sort_keys=False, allow_unicode=True)

    print("\nDONE")
    print(f"Train images: {counts['train']}")
    print(f"Val images:   {counts['val']}")
    print(f"Test images:  {counts['test']}")
    print(f"Total images: {sum(counts.values())}")
    print(f"Missing img:  {missing_images}")
    print(f"Empty labels: {empty_labels}")
    print(f"Used smooth vehicle images: {used_vehicle_smooth}")
    print(f"Fallback old vehicle images: {fallback_vehicle_old}")
    print(f"Preview: {preview_dir}")
    print(f"YAML:    {out_root / 'data.yaml'}")

    print("\nCount output:")
    count_dataset_images(out_root)


if __name__ == "__main__":
    main()
