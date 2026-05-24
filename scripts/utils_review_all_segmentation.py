from pathlib import Path
import argparse
import json
import shutil
import yaml

import cv2
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Chỉ giữ các class thật sự cần cho project
FINAL_CLASSES = [
    "dashed-white",
    "dashed-yellow",
    "double-solid-white",
    "main-lane",
    "other-lane",
    "solid-white",
    "solid-yellow",
    "turn-lane",
    "vehicle",
]

VEHICLE_CLASS = "vehicle"

# Các class rác hoặc class không dùng
IGNORE_CLASSES = {
    "dataset-classes-vehicle-lane-divider",
    "0",
    "4",
}


# BGR colors cho OpenCV
CLASS_COLORS = {
    "dashed-white": (255, 255, 255),
    "dashed-yellow": (0, 255, 255),
    "double-solid-white": (220, 220, 220),
    "main-lane": (255, 0, 255),
    "other-lane": (180, 0, 255),
    "solid-white": (255, 255, 180),
    "solid-yellow": (0, 220, 255),
    "turn-lane": (255, 120, 0),
    "vehicle": (0, 255, 0),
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
    """
    COCO polygon segmentation:
    segmentation = [[x1, y1, x2, y2, ...]]
    """
    if not isinstance(segmentation, list):
        return []

    polygons = []

    for poly in segmentation:
        if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0:
            polygons.append(poly)

    return polygons


def coco_polygon_to_yolo_line(class_id, poly, img_w, img_h):
    coords = []

    for i in range(0, len(poly), 2):
        x = clamp01(poly[i] / img_w)
        y = clamp01(poly[i + 1] / img_h)

        coords.append(f"{x:.6f}")
        coords.append(f"{y:.6f}")

    if len(coords) < 6:
        return None

    return f"{class_id} " + " ".join(coords)


def read_yolo_seg_file(label_path: Path, vehicle_class_id: int):
    """
    Vehicle dataset đang có class 0 = vehicle.
    Khi ghép vào final dataset, ta đổi class đó thành vehicle_class_id.
    """
    lines = []

    if not label_path.exists():
        return lines

    with open(label_path, "r", encoding="utf-8") as f:
        raw_lines = [line.strip() for line in f.readlines() if line.strip()]

    for line in raw_lines:
        parts = line.split()

        # YOLO segmentation phải có class + ít nhất 3 điểm = 7 phần tử
        if len(parts) < 7:
            continue

        # Bỏ class cũ, thay bằng class mới
        coords = parts[1:]
        new_line = f"{vehicle_class_id} " + " ".join(coords)
        lines.append(new_line)

    return lines


def yolo_line_to_points(line, img_w, img_h):
    parts = line.split()

    if len(parts) < 7:
        return None, None

    class_id = int(float(parts[0]))
    values = [float(x) for x in parts[1:]]

    if len(values) < 6 or len(values) % 2 != 0:
        return None, None

    pts = []

    for i in range(0, len(values), 2):
        x = int(round(values[i] * img_w))
        y = int(round(values[i + 1] * img_h))
        pts.append([x, y])

    if len(pts) < 3:
        return None, None

    return class_id, np.array(pts, dtype=np.int32)


def draw_one_polygon(img, overlay, points, class_name, opacity=0.30, line_thickness=2):
    color = CLASS_COLORS.get(class_name, (0, 255, 0))

    pts = points.reshape(-1, 1, 2)

    cv2.fillPoly(overlay, [pts], color=color)
    cv2.polylines(
        img,
        [pts],
        isClosed=True,
        color=color,
        thickness=line_thickness,
    )

    x_text = int(points[0][0])
    y_text = int(points[0][1])

    cv2.putText(
        img,
        class_name,
        (x_text, max(0, y_text - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        2,
    )


def draw_preview_from_yolo_lines(
    image,
    yolo_lines,
    class_names,
    opacity=0.30,
    line_thickness=2,
):
    img = image.copy()
    overlay = image.copy()

    img_h, img_w = image.shape[:2]

    for line in yolo_lines:
        class_id, points = yolo_line_to_points(line, img_w, img_h)

        if points is None:
            continue

        if class_id < 0 or class_id >= len(class_names):
            continue

        class_name = class_names[class_id]

        draw_one_polygon(
            img=img,
            overlay=overlay,
            points=points,
            class_name=class_name,
            opacity=opacity,
            line_thickness=line_thickness,
        )

    result = cv2.addWeighted(overlay, opacity, img, 1.0 - opacity, 0)

    return result


def collect_vehicle_label_index(vehicle_root: Path):
    """
    Đọc tất cả label vehicle đã smooth:
    dataset_vehicle_grabcut_smooth/labels/train/*.txt
    dataset_vehicle_grabcut_smooth/labels/val/*.txt
    dataset_vehicle_grabcut_smooth/labels/test/*.txt

    Return:
    {
        "image_stem": {
            "split": "train",
            "label_path": Path(...)
        }
    }
    """
    result = {}

    for split in ["train", "val", "test"]:
        lbl_dir = vehicle_root / "labels" / split

        if not lbl_dir.exists():
            continue

        for label_path in lbl_dir.glob("*.txt"):
            result[label_path.stem] = {
                "split": split,
                "label_path": label_path,
            }

    return result


def collect_vehicle_image_index(vehicle_root: Path):
    """
    Lấy danh sách ảnh từ dataset vehicle smooth để giữ đúng split đã tạo.
    """
    result = {}

    for split in ["train", "val", "test"]:
        img_dir = vehicle_root / "images" / split

        if not img_dir.exists():
            continue

        for img_path in img_dir.iterdir():
            if img_path.suffix.lower() in IMG_EXTS:
                result[img_path.stem] = {
                    "split": split,
                    "image_path": img_path,
                }

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--src", required=True, help="Thư mục COCO Segmentation gốc")
    parser.add_argument("--vehicle", required=True, help="Thư mục dataset vehicle smooth")
    parser.add_argument("--out", required=True, help="Thư mục output review/final dataset")
    parser.add_argument("--overwrite", type=int, default=0)

    parser.add_argument("--preview", type=int, default=500)
    parser.add_argument("--opacity", type=float, default=0.30)
    parser.add_argument("--line-thickness", type=int, default=2)

    parser.add_argument("--export-yolo", type=int, default=1)
    parser.add_argument("--copy-images", type=int, default=1)

    args = parser.parse_args()

    src_root = Path(args.src).resolve()
    vehicle_root = Path(args.vehicle).resolve()
    out_root = Path(args.out).resolve()

    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)

    out_root.mkdir(parents=True, exist_ok=True)

    ann_path = find_annotation_file(src_root)

    print(f"COCO annotation: {ann_path}")
    print(f"Vehicle smooth dataset: {vehicle_root}")
    print(f"Output: {out_root}")

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = sorted(coco["categories"], key=lambda x: x["id"])
    cat_id_to_name = {cat["id"]: cat["name"] for cat in categories}

    print("\nClass COCO gốc:")
    for cat in categories:
        print(f"id={cat['id']} | name={cat['name']}")

    final_class_to_id = {name: i for i, name in enumerate(FINAL_CLASSES)}

    print("\nClass final:")
    for i, name in enumerate(FINAL_CLASSES):
        print(f"{i}: {name}")

    images = coco["images"]
    annotations = coco["annotations"]

    anns_by_image_id = {}
    image_by_stem = {}

    for ann in annotations:
        anns_by_image_id.setdefault(ann["image_id"], []).append(ann)

    for img in images:
        stem = Path(img["file_name"]).stem
        image_by_stem[stem] = img

    vehicle_label_index = collect_vehicle_label_index(vehicle_root)
    vehicle_image_index = collect_vehicle_image_index(vehicle_root)

    if not vehicle_image_index:
        raise RuntimeError(
            "Không tìm thấy ảnh trong vehicle dataset. "
            "Hãy kiểm tra thư mục dataset_vehicle_grabcut_smooth/images/train|val|test"
        )

    print(f"\nẢnh trong vehicle smooth dataset: {len(vehicle_image_index)}")
    print(f"Label vehicle smooth tìm thấy: {len(vehicle_label_index)}")

    # Tạo thư mục output
    for split in ["train", "val", "test"]:
        if args.copy_images:
            (out_root / "images" / split).mkdir(parents=True, exist_ok=True)

        if args.export_yolo:
            (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    preview_dir = out_root / "preview_all"
    preview_dir.mkdir(parents=True, exist_ok=True)

    count_images = 0
    count_preview = 0
    count_missing_coco = 0
    count_missing_img = 0
    count_empty_labels = 0

    for stem, vinfo in vehicle_image_index.items():
        split = vinfo["split"]
        vehicle_img_path = vinfo["image_path"]

        coco_img_info = image_by_stem.get(stem)

        if coco_img_info is None:
            count_missing_coco += 1
            continue

        # Ưu tiên ảnh trong vehicle dataset vì nó đã được copy theo split.
        image_path = vehicle_img_path

        if not image_path.exists():
            image_path = find_image(src_root, coco_img_info["file_name"])

        if image_path is None or not image_path.exists():
            count_missing_img += 1
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            count_missing_img += 1
            continue

        img_h, img_w = image.shape[:2]

        yolo_lines = []

        # 1. Lấy tất cả class lane/vạch từ COCO gốc, bỏ vehicle cũ và class rác
        coco_anns = anns_by_image_id.get(coco_img_info["id"], [])

        for ann in coco_anns:
            old_cat_id = ann.get("category_id")
            class_name = cat_id_to_name.get(old_cat_id)

            if class_name is None:
                continue

            if class_name in IGNORE_CLASSES:
                continue

            # Quan trọng: bỏ vehicle cũ trong COCO,
            # vì ta sẽ thay bằng vehicle smooth mới.
            if class_name == VEHICLE_CLASS:
                continue

            if class_name not in final_class_to_id:
                continue

            new_class_id = final_class_to_id[class_name]

            polygons = extract_polygons(ann.get("segmentation", []))

            for poly in polygons:
                line = coco_polygon_to_yolo_line(
                    class_id=new_class_id,
                    poly=poly,
                    img_w=img_w,
                    img_h=img_h,
                )

                if line:
                    yolo_lines.append(line)

        # 2. Thêm vehicle smooth mới từ YOLO segmentation
        vehicle_class_id = final_class_to_id[VEHICLE_CLASS]
        vehicle_label_path = vehicle_label_index.get(stem, {}).get("label_path")

        if vehicle_label_path is not None:
            vehicle_lines = read_yolo_seg_file(
                label_path=vehicle_label_path,
                vehicle_class_id=vehicle_class_id,
            )
            yolo_lines.extend(vehicle_lines)

        if not yolo_lines:
            count_empty_labels += 1

        # 3. Copy ảnh sang dataset final
        if args.copy_images:
            dst_img = out_root / "images" / split / Path(image_path).name
            shutil.copy2(image_path, dst_img)

        # 4. Ghi label YOLO segmentation final
        if args.export_yolo:
            dst_lbl = out_root / "labels" / split / f"{stem}.txt"

            with open(dst_lbl, "w", encoding="utf-8") as f:
                if yolo_lines:
                    f.write("\n".join(yolo_lines) + "\n")
                else:
                    f.write("")

        # 5. Vẽ preview tất cả nhãn
        if count_preview < args.preview:
            preview_img = draw_preview_from_yolo_lines(
                image=image,
                yolo_lines=yolo_lines,
                class_names=FINAL_CLASSES,
                opacity=args.opacity,
                line_thickness=args.line_thickness,
            )

            preview_path = preview_dir / f"{count_preview:04d}_{Path(image_path).name}"
            cv2.imwrite(str(preview_path), preview_img)
            count_preview += 1

        count_images += 1

    # 6. Ghi data.yaml final
    if args.export_yolo:
        yaml_data = {
            "path": str(out_root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(FINAL_CLASSES),
            "names": FINAL_CLASSES,
        }

        with open(out_root / "data.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(
                yaml_data,
                f,
                sort_keys=False,
                allow_unicode=True,
            )

    print("\nDONE")
    print(f"Images processed: {count_images}")
    print(f"Preview images:   {count_preview}")
    print(f"Missing COCO:     {count_missing_coco}")
    print(f"Missing images:   {count_missing_img}")
    print(f"Empty labels:     {count_empty_labels}")
    print(f"Preview folder:   {preview_dir}")

    if args.export_yolo:
        print(f"Final YAML:       {out_root / 'data.yaml'}")

    print("\nKiểm tra:")
    print("1. Mở thư mục preview_all để xem tất cả nhãn.")
    print("2. Vehicle phải là mask smooth mới.")
    print("3. Lane/vạch phải hiện lại đầy đủ.")
    print("4. Không còn class rác: dataset-classes-vehicle-lane-divider, 0, 4.")
    print("5. Nếu preview ổn, thư mục output này có thể dùng làm dataset YOLO segmentation final.")


if __name__ == "__main__":
    main()