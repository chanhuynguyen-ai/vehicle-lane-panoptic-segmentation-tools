from pathlib import Path
import argparse
import json
import random
import shutil
import yaml

import cv2
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VEHICLE_CLASS = "vehicle"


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


def ellipse_kernel(k):
    k = int(max(1, k))

    if k % 2 == 0:
        k += 1

    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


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


def polygons_to_mask(polygons, img_w, img_h):
    mask = np.zeros((img_h, img_w), dtype=np.uint8)

    for poly in polygons:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)

        pts[:, 0] = np.clip(pts[:, 0], 0, img_w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, img_h - 1)

        pts = np.round(pts).astype(np.int32)

        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 255)

    return mask


def fill_holes(mask):
    h, w = mask.shape[:2]

    flood = mask.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)

    cv2.floodFill(flood, flood_mask, (0, 0), 255)

    inv = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(mask, inv)

    return filled


def remove_small_components(mask, min_area):
    if min_area <= 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    out = np.zeros_like(mask)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_area:
            out[labels == i] = 255

    return out


def mask_bbox(mask, pad_px, img_w, img_h):
    ys, xs = np.where(mask > 0)

    if len(xs) == 0 or len(ys) == 0:
        return None

    x1 = max(0, int(xs.min()) - pad_px)
    y1 = max(0, int(ys.min()) - pad_px)
    x2 = min(img_w - 1, int(xs.max()) + pad_px)
    y2 = min(img_h - 1, int(ys.max()) + pad_px)

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def safe_grabcut_refine(
    image,
    raw_mask,
    pad_ratio=0.08,
    iter_count=3,
    core_erode=5,
    allowed_expand=4,
):
    """
    Refine mask bằng GrabCut dựa trên ảnh gốc.
    raw_mask là mask vehicle từ COCO polygon.
    """
    h, w = raw_mask.shape[:2]
    area = int(np.count_nonzero(raw_mask))

    if area <= 0:
        return raw_mask

    ys, xs = np.where(raw_mask > 0)

    if len(xs) == 0 or len(ys) == 0:
        return raw_mask

    bw = xs.max() - xs.min() + 1
    bh = ys.max() - ys.min() + 1

    pad_px = int(max(bw, bh) * pad_ratio)
    pad_px = max(4, pad_px)

    box = mask_bbox(raw_mask, pad_px, w, h)

    if box is None:
        return raw_mask

    x1, y1, x2, y2 = box

    crop_img = image[y1:y2 + 1, x1:x2 + 1].copy()
    crop_raw = raw_mask[y1:y2 + 1, x1:x2 + 1].copy()

    ch, cw = crop_raw.shape[:2]

    if ch < 8 or cw < 8:
        return raw_mask

    gc_mask = np.full((ch, cw), cv2.GC_PR_BGD, dtype=np.uint8)

    # Vùng raw mask là probable foreground
    gc_mask[crop_raw > 0] = cv2.GC_PR_FGD

    # Core chắc chắn là foreground
    core_kernel = max(3, int(core_erode))

    if core_kernel % 2 == 0:
        core_kernel += 1

    core = cv2.erode(crop_raw, ellipse_kernel(core_kernel), iterations=1)

    if np.count_nonzero(core) > 10:
        gc_mask[core > 0] = cv2.GC_FGD
    else:
        gc_mask[crop_raw > 0] = cv2.GC_FGD

    # Mép crop chắc chắn là background
    border = 2
    gc_mask[:border, :] = cv2.GC_BGD
    gc_mask[-border:, :] = cv2.GC_BGD
    gc_mask[:, :border] = cv2.GC_BGD
    gc_mask[:, -border:] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            crop_img,
            gc_mask,
            None,
            bgd_model,
            fgd_model,
            iter_count,
            cv2.GC_INIT_WITH_MASK,
        )
    except cv2.error:
        return raw_mask

    refined_crop = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    # Không cho GrabCut phình quá xa khỏi polygon gốc
    allowed_kernel_size = allowed_expand * 2 + 1
    allowed = cv2.dilate(
        crop_raw,
        ellipse_kernel(allowed_kernel_size),
        iterations=1,
    )

    refined_crop = cv2.bitwise_and(refined_crop, allowed)

    # Luôn giữ core của xe
    refined_crop = cv2.bitwise_or(refined_crop, core)

    refined = np.zeros_like(raw_mask)
    refined[y1:y2 + 1, x1:x2 + 1] = refined_crop

    return refined


def smooth_mask(mask, close_kernel=5, open_kernel=1, blur_ksize=3):
    out = mask.copy()

    out = fill_holes(out)

    if close_kernel > 1:
        out = cv2.morphologyEx(
            out,
            cv2.MORPH_CLOSE,
            ellipse_kernel(close_kernel),
            iterations=1,
        )

    if open_kernel > 1:
        out = cv2.morphologyEx(
            out,
            cv2.MORPH_OPEN,
            ellipse_kernel(open_kernel),
            iterations=1,
        )

    if blur_ksize > 1:
        if blur_ksize % 2 == 0:
            blur_ksize += 1

        out = cv2.GaussianBlur(out, (blur_ksize, blur_ksize), 0)
        _, out = cv2.threshold(out, 127, 255, cv2.THRESH_BINARY)

    return out


def get_largest_contour_points(mask, min_area=10):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        return None

    valid = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area >= min_area:
            valid.append(cnt)

    if not valid:
        return None

    cnt = max(valid, key=cv2.contourArea)
    pts = cnt.reshape(-1, 2).astype(np.float32)

    if len(pts) < 3:
        return None

    return pts


def resample_closed_polygon(points, target_n=160):
    if points is None or len(points) < 3:
        return points

    pts = np.asarray(points, dtype=np.float32)
    n = len(pts)

    lengths = []
    total = 0.0

    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]

        d = np.linalg.norm(p1 - p0)
        lengths.append(d)
        total += d

    if total <= 1e-6:
        return pts

    target_n = max(20, int(target_n))
    step = total / target_n

    new_pts = []
    cur_edge = 0
    cur_pos = 0.0

    for s in np.arange(0, total, step):
        while cur_edge < n - 1 and cur_pos + lengths[cur_edge] < s:
            cur_pos += lengths[cur_edge]
            cur_edge += 1

        p0 = pts[cur_edge]
        p1 = pts[(cur_edge + 1) % n]
        edge_len = max(lengths[cur_edge], 1e-6)

        t = (s - cur_pos) / edge_len
        t = max(0.0, min(1.0, t))

        p = (1.0 - t) * p0 + t * p1
        new_pts.append(p)

    return np.array(new_pts, dtype=np.float32)


def chaikin_smooth(points, iterations=2):
    if points is None or len(points) < 3:
        return points

    pts = points.astype(np.float32)

    for _ in range(iterations):
        new_pts = []
        n = len(pts)

        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]

            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1

            new_pts.append(q)
            new_pts.append(r)

        pts = np.array(new_pts, dtype=np.float32)

    return pts


def simplify_polygon(points, epsilon_ratio=0.002, min_points=14, max_points=260):
    if points is None or len(points) < 3:
        return None

    contour = points.reshape(-1, 1, 2).astype(np.float32)
    peri = cv2.arcLength(contour, True)

    ratio = epsilon_ratio
    epsilon = max(0.2, ratio * peri)

    approx = cv2.approxPolyDP(contour, epsilon, True)
    pts = approx.reshape(-1, 2)

    # Nếu quá nhiều điểm thì tăng epsilon dần
    while len(pts) > max_points and ratio < 0.02:
        ratio *= 1.12
        epsilon = max(0.2, ratio * peri)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        pts = approx.reshape(-1, 2)

    # Nếu quá ít điểm thì giảm epsilon để giữ hình
    if len(pts) < min_points and len(points) >= min_points:
        epsilon = max(0.1, epsilon_ratio * 0.35 * peri)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        pts = approx.reshape(-1, 2)

    if len(pts) < 3:
        return None

    return pts.astype(np.float32)


def points_to_yolo_seg(points, img_w, img_h, class_id=0):
    coords = []

    for x, y in points:
        coords.append(f"{clamp01(x / img_w):.6f}")
        coords.append(f"{clamp01(y / img_h):.6f}")

    if len(coords) < 6:
        return None

    return f"{class_id} " + " ".join(coords)


def process_vehicle_ann(image, ann, img_w, img_h, args):
    polygons = extract_polygons(ann.get("segmentation", []))

    if not polygons:
        return None

    raw_mask = polygons_to_mask(polygons, img_w, img_h)

    if raw_mask.max() == 0:
        return None

    area = int(np.count_nonzero(raw_mask))

    # Với xe nhỏ, GrabCut dễ làm hỏng nên chỉ smooth nhẹ
    if area >= args.grabcut_min_area:
        refined = safe_grabcut_refine(
            image=image,
            raw_mask=raw_mask,
            pad_ratio=args.grabcut_pad_ratio,
            iter_count=args.grabcut_iter,
            core_erode=args.core_erode,
            allowed_expand=args.allowed_expand,
        )
    else:
        refined = raw_mask.copy()

    refined = smooth_mask(
        refined,
        close_kernel=args.close_kernel,
        open_kernel=args.open_kernel,
        blur_ksize=args.blur_ksize,
    )

    refined = remove_small_components(
        refined,
        min_area=args.min_component_area,
    )

    points = get_largest_contour_points(
        refined,
        min_area=args.min_area,
    )

    if points is None:
        return None

    points = resample_closed_polygon(
        points,
        target_n=args.resample_points,
    )

    points = chaikin_smooth(
        points,
        iterations=args.chaikin_iter,
    )

    points = simplify_polygon(
        points,
        epsilon_ratio=args.epsilon_ratio,
        min_points=args.min_points,
        max_points=args.max_points,
    )

    if points is None:
        return None

    points[:, 0] = np.clip(points[:, 0], 0, img_w - 1)
    points[:, 1] = np.clip(points[:, 1], 0, img_h - 1)

    return points


def split_dataset_images(images, val_ratio, test_ratio, seed):
    """
    Đã đổi tên từ split_images -> split_dataset_images
    để tránh lỗi UnboundLocalError do trùng tên biến trong main().
    """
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


def draw_preview(image, points_list, out_path, opacity=0.32, line_thickness=2):
    img = image.copy()
    overlay = img.copy()

    for points in points_list:
        if points is None or len(points) < 3:
            continue

        pts = np.round(points).astype(np.int32).reshape(-1, 1, 2)

        cv2.fillPoly(overlay, [pts], color=(0, 255, 0))

        cv2.polylines(
            img,
            [pts],
            isClosed=True,
            color=(0, 255, 0),
            thickness=line_thickness,
        )

        x_text = int(pts[0][0][0])
        y_text = int(pts[0][0][1])

        cv2.putText(
            img,
            "vehicle",
            (x_text, max(0, y_text - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    img = cv2.addWeighted(overlay, opacity, img, 1.0 - opacity, 0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--src", required=True, help="Thư mục dataset COCO Segmentation gốc")
    parser.add_argument("--out", required=True, help="Thư mục output YOLO Segmentation")
    parser.add_argument("--overwrite", type=int, default=0)

    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--negative-ratio", type=float, default=0.10)
    parser.add_argument("--preview", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)

    # GrabCut refine
    parser.add_argument("--grabcut-min-area", type=int, default=700)
    parser.add_argument("--grabcut-pad-ratio", type=float, default=0.10)
    parser.add_argument("--grabcut-iter", type=int, default=4)
    parser.add_argument("--core-erode", type=int, default=5)
    parser.add_argument("--allowed-expand", type=int, default=5)

    # Smooth mask
    parser.add_argument("--close-kernel", type=int, default=5)
    parser.add_argument("--open-kernel", type=int, default=1)
    parser.add_argument("--blur-ksize", type=int, default=3)
    parser.add_argument("--min-component-area", type=int, default=10)

    # Polygon smoothing
    parser.add_argument("--resample-points", type=int, default=220)
    parser.add_argument("--chaikin-iter", type=int, default=3)
    parser.add_argument("--epsilon-ratio", type=float, default=0.002)
    parser.add_argument("--min-area", type=float, default=10)
    parser.add_argument("--min-points", type=int, default=14)
    parser.add_argument("--max-points", type=int, default=260)

    # Preview
    parser.add_argument("--opacity", type=float, default=0.32)
    parser.add_argument("--line-thickness", type=int, default=2)

    args = parser.parse_args()

    src_root = Path(args.src).resolve()
    out_root = Path(args.out).resolve()

    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)

    ann_path = find_annotation_file(src_root)

    print(f"Annotation file: {ann_path}")

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = sorted(coco["categories"], key=lambda x: x["id"])

    vehicle_cat_id = None

    print("\nClass trong dataset:")

    for cat in categories:
        print(f"id={cat['id']} | name={cat['name']}")

        if cat["name"] == VEHICLE_CLASS:
            vehicle_cat_id = cat["id"]

    if vehicle_cat_id is None:
        raise ValueError("Không tìm thấy class vehicle.")

    print(f"\nvehicle category_id = {vehicle_cat_id}")

    images = coco["images"]
    annotations = coco["annotations"]

    anns_by_image = {}

    for ann in annotations:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    selected = []

    random.seed(args.seed)

    for img in images:
        anns = anns_by_image.get(img["id"], [])

        has_vehicle = any(
            a.get("category_id") == vehicle_cat_id
            for a in anns
        )

        if has_vehicle:
            selected.append(img)
        else:
            if random.random() < args.negative_ratio:
                selected.append(img)

    print("\nThông tin:")
    print(f"Tổng ảnh gốc: {len(images)}")
    print(f"Ảnh được chọn: {len(selected)}")
    print("Output: YOLO segmentation")
    print("BBox: KHÔNG xuất")
    print("Method: GrabCut edge-aware refine + smooth polygon")

    split_dict = split_dataset_images(
        selected,
        args.val_ratio,
        args.test_ratio,
        args.seed,
    )

    for split in ["train", "val", "test"]:
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    copied = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    empty_labels = 0
    missing_images = 0
    skipped_vehicle = 0
    preview_done = 0

    for split, image_list in split_dict.items():
        for img_info in image_list:
            img_id = img_info["id"]
            file_name = img_info["file_name"]

            src_img_path = find_image(src_root, file_name)

            if src_img_path is None:
                missing_images += 1
                continue

            image = cv2.imread(str(src_img_path))

            if image is None:
                missing_images += 1
                continue

            img_h, img_w = image.shape[:2]
            anns = anns_by_image.get(img_id, [])

            label_lines = []
            preview_points = []

            for ann in anns:
                if ann.get("category_id") != vehicle_cat_id:
                    continue

                points = process_vehicle_ann(
                    image=image,
                    ann=ann,
                    img_w=img_w,
                    img_h=img_h,
                    args=args,
                )

                if points is None:
                    skipped_vehicle += 1
                    continue

                line = points_to_yolo_seg(
                    points,
                    img_w,
                    img_h,
                    class_id=0,
                )

                if line:
                    label_lines.append(line)
                    preview_points.append(points)
                else:
                    skipped_vehicle += 1

            dst_img = out_root / "images" / split / Path(file_name).name
            dst_lbl = out_root / "labels" / split / f"{Path(file_name).stem}.txt"

            shutil.copy2(src_img_path, dst_img)

            with open(dst_lbl, "w", encoding="utf-8") as f:
                if label_lines:
                    f.write("\n".join(label_lines) + "\n")
                else:
                    f.write("")
                    empty_labels += 1

            copied[split] += 1

            if args.preview > 0 and preview_done < args.preview and preview_points:
                preview_path = out_root / "preview" / f"{preview_done:04d}_{Path(file_name).name}"

                draw_preview(
                    image=image,
                    points_list=preview_points,
                    out_path=preview_path,
                    opacity=args.opacity,
                    line_thickness=args.line_thickness,
                )

                preview_done += 1

    yaml_data = {
        "path": str(out_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": ["vehicle"],
    }

    with open(out_root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            yaml_data,
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    print("\nDONE")
    print(f"Output: {out_root}")
    print(f"Train: {copied['train']}")
    print(f"Val:   {copied['val']}")
    print(f"Test:  {copied['test']}")
    print(f"Empty labels: {empty_labels}")
    print(f"Missing images: {missing_images}")
    print(f"Skipped vehicle: {skipped_vehicle}")
    print(f"Preview images: {preview_done}")
    print(f"YAML: {out_root / 'data.yaml'}")

    print("\nKiểm tra:")
    print("1. Mở thư mục preview.")
    print("2. Nếu xe lớn bám tốt hơn và viền mượt hơn, dùng dataset này.")
    print("3. Nếu xe nhỏ bị mất chi tiết, tăng --grabcut-min-area lên 1200.")
    print("4. Nếu mask phình ra đường, giảm --allowed-expand xuống 3.")
    print("5. Nếu viền vẫn gãy, tăng --resample-points và --chaikin-iter.")


if __name__ == "__main__":
    main()