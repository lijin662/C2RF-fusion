import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def get_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"找不到目录：{folder}")

    result = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            if path.stem in result:
                raise ValueError(f"出现重复文件编号：{path.stem}")
            result[path.stem] = path
    return result


def main(args):
    source = args.source.resolve()
    output = args.output_root.resolve()

    # 优先使用低分辨率可见光，否则使用高分辨率版本。
    if args.vis_dir:
        visible_folder = source / args.vis_dir
    else:
        visible_folder = next(
            (
                source / name
                for name in ("crop_LR_visible", "crop_HR_visible")
                if (source / name).is_dir()
            ),
            None,
        )
        if visible_folder is None:
            raise FileNotFoundError("找不到 crop_LR_visible 或 crop_HR_visible")

    infrared_folder = source / args.ir_dir
    visible = get_images(visible_folder)
    infrared = get_images(infrared_folder)

    names = sorted(set(visible) & set(infrared))
    if len(names) < 3:
        raise ValueError(f"配对数量不足：{len(names)}")

    print(f"可见光：{visible_folder}")
    print(f"红外：  {infrared_folder}")
    print(f"同编号配对：{len(names)}")
    print(f"未配对跳过：可见光 {len(visible) - len(names)}，红外 {len(infrared) - len(names)}")

    random.Random(args.seed).shuffle(names)
    n_train = max(1, int(len(names) * 0.8))
    n_val = max(1, int(len(names) * 0.1))

    splits = {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:],
    }

    # 避免不同划分重复运行后，遗留图片混进新的训练/测试集。
    for split, selected in splits.items():
        expected = {f"{name}.png" for name in selected}
        for modality in ("vi", "ir"):
            folder = output / split / "RoadScene" / modality
            if folder.exists():
                existing = {
                    p.name for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in EXTENSIONS
                }
                if existing - expected:
                    raise ValueError(
                        f"{folder} 含有其他划分的图片，请换一个空的 --output_root"
                    )

    resized = 0
    for split, selected in splits.items():
        root = output / split / "RoadScene"
        (root / "vi").mkdir(parents=True, exist_ok=True)
        (root / "ir").mkdir(parents=True, exist_ok=True)
        records = []

        for index, name in enumerate(selected, 1):
            with Image.open(visible[name]) as image:
                vi = ImageOps.exif_transpose(image).convert("RGB")

            with Image.open(infrared[name]) as image:
                ir = ImageOps.exif_transpose(image).convert("L")

            original_size = vi.size
            if vi.size != ir.size:
                # 统一像素尺寸；这里不执行额外的几何配准。
                vi = vi.resize(ir.size, Image.Resampling.BICUBIC)
                resized += 1

            vi.save(root / "vi" / f"{name}.png")
            ir.save(root / "ir" / f"{name}.png")

            records.append({
                "name": name,
                "visible_source": str(visible[name]),
                "infrared_source": str(infrared[name]),
                "visible_original_size": list(original_size),
                "output_size": list(ir.size),
            })

            if index % 50 == 0 or index == len(selected):
                print(f"{split}: {index}/{len(selected)}")

        manifest = {
            "seed": args.seed,
            "split": split,
            "split_type": "固定种子的随机 8:1:1 划分，非官方划分",
            "pairs": len(selected),
            "images": records,
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(f"\n完成，共 {len(names)} 对，其中 {resized} 对缩放了可见光。")
    print(f"输出：{output}")
    for split, selected in splits.items():
        print(f"  {split}: {len(selected)} 对")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, default=Path("./dataset"))
    parser.add_argument("--vis_dir", default=None)
    parser.add_argument("--ir_dir", default="cropinfrared")
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())