import os
from pathlib import Path
from roboflow import Roboflow


WORKSPACE_ID = "computervisionrospi5"

# Project mới trên Roboflow.
# Dùng chữ thường, không dấu, không khoảng trắng.
NEW_PROJECT_ID = "computervisionrospi5-all-classes-smooth-v2-full"

BATCH_NAME = "all-classes-smooth-vehicle-full-v2"

# Dataset final đầy đủ 4492 ảnh.
DATASET_PATH = Path("dataset_all_seg_with_smooth_vehicle_FULL")


def count_files(folder: Path, exts):
    if not folder.exists():
        return 0

    return sum(
        1 for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )


def check_dataset(dataset_path: Path):
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    if not dataset_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset: {dataset_path}")

    if not (dataset_path / "data.yaml").exists():
        raise FileNotFoundError("Không tìm thấy data.yaml")

    total_images = 0
    total_labels = 0

    for split in ["train", "val", "test"]:
        img_dir = dataset_path / "images" / split
        lbl_dir = dataset_path / "labels" / split

        if not img_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy: {img_dir}")

        if not lbl_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy: {lbl_dir}")

        n_img = count_files(img_dir, image_exts)
        n_lbl = count_files(lbl_dir, {".txt"})

        total_images += n_img
        total_labels += n_lbl

        print(f"{split}: images={n_img}, labels={n_lbl}")

    print(f"\nTotal images: {total_images}")
    print(f"Total labels: {total_labels}")

    if total_images != 4492:
        raise RuntimeError(
            f"Dataset chưa đủ 4492 ảnh. Hiện tại chỉ có {total_images} ảnh. Dừng upload."
        )

    return total_images, total_labels


def main():
    api_key = os.environ.get("ROBOFLOW_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Chưa có ROBOFLOW_API_KEY. "
            "Hãy set bằng PowerShell: $env:ROBOFLOW_API_KEY=\"KEY_CUA_BAN\""
        )

    check_dataset(DATASET_PATH)

    print("\nUploading to Roboflow...")
    print(f"Workspace: {WORKSPACE_ID}")
    print(f"Project:   {NEW_PROJECT_ID}")
    print(f"Batch:     {BATCH_NAME}")
    print(f"Dataset:   {DATASET_PATH.resolve()}")
    print("Project type: instance-segmentation")

    rf = Roboflow(api_key=api_key)
    workspace = rf.workspace(WORKSPACE_ID)

    workspace.upload_dataset(
        str(DATASET_PATH),
        NEW_PROJECT_ID,
        num_workers=2,
        project_license="MIT",
        project_type="instance-segmentation",
        batch_name=BATCH_NAME,
        num_retries=10,
        is_prediction=False,
    )

    print("\n============================================================")
    print("DONE - UPLOAD FINISHED")
    print("============================================================")
    print(f"Workspace: {WORKSPACE_ID}")
    print(f"Project:   {NEW_PROJECT_ID}")
    print("\nVào Roboflow kiểm tra số ảnh, class và mask trước khi Generate Version.")


if __name__ == "__main__":
    main()