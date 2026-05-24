from pathlib import Path
import argparse
import shutil
import yaml
import cv2
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Màu theo OpenCV là BGR
# Có thể chỉnh nếu em muốn màu khác
# Màu theo OpenCV là BGR, không phải RGB.
# Màu được gán theo bảng class Roboflow em gửi.
DEFAULT_CLASS_COLORS = {
    "0": (255, 0, 0),                    # blue
    "4": (0, 128, 128),                  # olive

    "dashed-white": (255, 0, 255),       # magenta
    "dashed-yellow": (255, 140, 20),     # blue/cyan-blue
    "double-solid-white": (70, 95, 160), # brown

    "lane_line": (90, 0, 255),           # pink/red
    "lane-line": (90, 0, 255),           # alias nếu có
    "line-lane": (90, 0, 255),           # alias nếu có

    "main-lane": (0, 255, 200),          # lime green
    "other-lane": (255, 40, 140),        # purple
    "solid-white": (0, 105, 140),        # brown/olive
    "solid-yellow": (0, 255, 255),       # yellow
    "turn-lane": (0, 128, 255),          # orange
    "vehicle": (210, 255, 0),            # turquoise/cyan
}

# Thứ tự vẽ: cái nào nhỏ hơn vẽ trước
# lane nền trước, line sau, vehicle sau cùng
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


def find_data_yaml(dataset_root: Path):
    p = dataset_root / "data.yaml"
    if p.exists():
        return p
    raise FileNotFoundError(f"Không tìm thấy data.yaml trong {dataset_root}")


def load_class_names(dataset_root: Path):
    yaml_path = find_data_yaml(dataset_root)

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data.get("names", None)

    if names is None:
        raise ValueError("data.yaml không có trường 'names'.")

    if isinstance(names, dict):
        max_id = max(int(k) for k in names.keys())
        ordered = [""] * (max_id + 1)
        for k, v in names.items():
            ordered[int(k)] = str(v)
        return ordered

    if isinstance(names, list):
        return [str(x) for x in names]

    raise ValueError("Trường 'names' trong data.yaml không hợp lệ.")


def read_yolo_seg_file(label_path: Path):
    items = []

    if not label_path.exists():
        return items

    with open(label_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    for line in lines:
        parts = line.split()

        # segmentation cần class + >= 3 điểm => tối thiểu 7 phần tử
        if len(parts) < 7:
            continue

        try:
            class_id = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            continue

        if len(coords) < 6 or len(coords) % 2 != 0:
            continue

        items.append((class_id, coords))

    return items


def yolo_coords_to_points(coords, img_w, img_h):
    pts = []

    for i in range(0, len(coords), 2):
        x = int(round(coords[i] * img_w))
        y = int(round(coords[i + 1] * img_h))
        pts.append([x, y])

    if len(pts) < 3:
        return None

    return np.array(pts, dtype=np.int32)


def get_class_color(class_name):
    return DEFAULT_CLASS_COLORS.get(class_name, (0, 255, 0))


def get_draw_priority(class_name):
    return DRAW_PRIORITY.get(class_name, 50)


def draw_semantic_style(
    image,
    polygons,
    class_names,
    background_brightness=0.30,
    fill_alpha=1.0,
    show_outlines=False,
    outline_thickness=2,
    show_labels=False,
):
    """
    polygons: list[(class_id, points)]
    """
    img_h, img_w = image.shape[:2]

    # Làm tối nền giống ảnh mẫu
    base = (image.astype(np.float32) * background_brightness).clip(0, 255).astype(np.uint8)

    # Sắp theo priority để vẽ đúng lớp
    sortable = []

    for class_id, points in polygons:
        if class_id < 0 or class_id >= len(class_names):
            continue

        class_name = class_names[class_id]
        priority = get_draw_priority(class_name)

        sortable.append((priority, class_name, points))

    sortable.sort(key=lambda x: x[0])

    overlay = base.copy()

    for _, class_name, points in sortable:
        color = get_class_color(class_name)
        pts = points.reshape(-1, 1, 2)

        cv2.fillPoly(overlay, [pts], color=color)

    if fill_alpha < 1.0:
        result = cv2.addWeighted(overlay, fill_alpha, base, 1.0 - fill_alpha, 0)
    else:
        result = overlay.copy()

    # Vẽ viền nếu muốn
    if show_outlines:
        for _, class_name, points in sortable:
            color = get_class_color(class_name)
            pts = points.reshape(-1, 1, 2)

            cv2.polylines(
                result,
                [pts],
                isClosed=True,
                color=color,
                thickness=outline_thickness,
            )

    # Vẽ text nếu muốn
    if show_labels:
        for _, class_name, points in sortable:
            color = get_class_color(class_name)
            x_text = int(points[0][0])
            y_text = int(points[0][1])

            cv2.putText(
                result,
                class_name,
                (x_text, max(0, y_text - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
            )

    return result


def collect_images(dataset_root: Path):
    result = []

    for split in ["train", "val", "test"]:
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split

        if not img_dir.exists() or not lbl_dir.exists():
            continue

        for img_path in img_dir.iterdir():
            if img_path.suffix.lower() not in IMG_EXTS:
                continue

            label_path = lbl_dir / f"{img_path.stem}.txt"

            result.append({
                "split": split,
                "image_path": img_path,
                "label_path": label_path,
            })

    return result


def save_split_preview(result_img, out_root: Path, split: str, filename: str):
    out_dir = out_root / split
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / filename
    cv2.imwrite(str(out_path), result_img)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True, help="Dataset YOLO segmentation final")
    parser.add_argument("--out", required=True, help="Thư mục output preview semantic-style")
    parser.add_argument("--overwrite", type=int, default=0)

    parser.add_argument("--preview", type=int, default=500)
    parser.add_argument("--background-brightness", type=float, default=0.30)
    parser.add_argument("--fill-alpha", type=float, default=1.0)

    parser.add_argument("--show-outlines", type=int, default=0)
    parser.add_argument("--outline-thickness", type=int, default=2)
    parser.add_argument("--show-labels", type=int, default=0)

    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()
    out_root = Path(args.out).resolve()

    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)

    out_root.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names(dataset_root)
    items = collect_images(dataset_root)

    print(f"Dataset: {dataset_root}")
    print(f"Output : {out_root}")
    print("\nClass names:")
    for i, name in enumerate(class_names):
        print(f"{i}: {name}")

    print(f"\nSố ảnh tìm thấy: {len(items)}")

    count_done = 0
    count_missing = 0

    for item in items:
        if count_done >= args.preview:
            break

        image_path = item["image_path"]
        label_path = item["label_path"]
        split = item["split"]

        image = cv2.imread(str(image_path))

        if image is None:
            count_missing += 1
            continue

        img_h, img_w = image.shape[:2]

        raw_items = read_yolo_seg_file(label_path)
        polygons = []

        for class_id, coords in raw_items:
            points = yolo_coords_to_points(coords, img_w, img_h)

            if points is None:
                continue

            polygons.append((class_id, points))

        result = draw_semantic_style(
            image=image,
            polygons=polygons,
            class_names=class_names,
            background_brightness=args.background_brightness,
            fill_alpha=args.fill_alpha,
            show_outlines=bool(args.show_outlines),
            outline_thickness=args.outline_thickness,
            show_labels=bool(args.show_labels),
        )

        save_split_preview(
            result_img=result,
            out_root=out_root,
            split=split,
            filename=image_path.name,
        )

        count_done += 1

    print("\nDONE")
    print(f"Preview đã tạo: {count_done}")
    print(f"Ảnh lỗi đọc    : {count_missing}")
    print(f"Thư mục output : {out_root}")

    print("\nGợi ý:")
    print("1. Nếu muốn giống ảnh mẫu hơn nữa, giữ --fill-alpha 1.0")
    print("2. Nếu muốn nền thấy rõ hơn, tăng --background-brightness lên 0.35 hoặc 0.40")
    print("3. Nếu muốn hiện tên class, dùng --show-labels 1")
    print("4. Nếu muốn hiện viền mask, dùng --show-outlines 1")


if __name__ == "__main__":
    main()