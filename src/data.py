"""Dataset indexing, deterministic sample-based splitting, and PyTorch Dataset."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Iterable, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

FILENAME_RE = re.compile(
    r"_(?P<well>[A-P]\d{2})_C(?P<cells>\d+)_F(?P<blur>\d+)_s(?P<sample>\d+)_w(?P<stain>\d+)",
    re.IGNORECASE,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def _normalize_path(path: Path) -> str:
    """Return a portable POSIX path relative to CWD when inside CWD."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def index_dataset(image_dir: str) -> pd.DataFrame:
    """Parse every TIF filename into columns:
    path, well, cells(int), blur(int), sample(int), stain(int).

    Asserts that the number of parsed rows equals the number of TIF files found.
    Raises ValueError on any unparsed filename, listing the offenders.
    """
    root = Path(image_dir)
    if not root.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")

    tif_files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    )
    if not tif_files:
        raise FileNotFoundError(f"No .tif/.tiff files found under: {image_dir}")

    rows = []
    offenders = []
    for p in tif_files:
        m = FILENAME_RE.search(p.name)
        if m is None:
            offenders.append(str(p))
            continue
        rows.append(
            {
                "path": _normalize_path(p),
                "well": m.group("well").upper(),
                "cells": int(m.group("cells")),
                "blur": int(m.group("blur")),
                "sample": int(m.group("sample")),
                "stain": int(m.group("stain")),
            }
        )

    if offenders:
        preview = "\n".join(offenders[:20])
        raise ValueError(
            f"Failed to parse {len(offenders)} of {len(tif_files)} TIF filenames:\n{preview}"
        )

    df = pd.DataFrame(rows)
    assert len(df) == len(tif_files), (
        f"Parsed row count ({len(df)}) != TIF file count ({len(tif_files)})"
    )
    df = df.sort_values(["blur", "cells", "sample", "stain", "well", "path"]).reset_index(drop=True)
    return df


def make_splits(
    df: pd.DataFrame,
    stain: int = 2,
    focus_blur: int = 1,
    seed: int = 0,
    out_path: str | None = "results/splits.csv",
) -> pd.DataFrame:
    """Add a 'split' column. Split BY SAMPLE INDEX, never randomly by row.

    In-focus rows (blur == focus_blur):
      samples 1-15  -> 'train'
      samples 16-20 -> 'val'
      samples 21-25 -> 'test_infocus'
    All other blur levels -> 'test_ood'.
    Persist to results/splits.csv.
    """
    _ = seed  # Split is strictly deterministic by sample index.
    sub = df[df["stain"] == stain].copy()
    if sub.empty:
        raise ValueError(f"No rows found for stain={stain}")

    def _assign_split(row: pd.Series) -> str:
        if row["blur"] != focus_blur:
            return "test_ood"
        s = int(row["sample"])
        if 1 <= s <= 15:
            return "train"
        if 16 <= s <= 20:
            return "val"
        if 21 <= s <= 25:
            return "test_infocus"
        raise ValueError(f"Unexpected sample index {s} for in-focus row: {row['path']}")

    sub["split"] = sub.apply(_assign_split, axis=1)

    # Guardrail check: train, val, and test_infocus must share no (well, sample) pair.
    infocus_splits = ["train", "val", "test_infocus"]
    pairs_by_split = {
        sp: set(zip(sub.loc[sub["split"] == sp, "well"], sub.loc[sub["split"] == sp, "sample"]))
        for sp in infocus_splits
    }
    for i, s1 in enumerate(infocus_splits):
        for s2 in infocus_splits[i + 1:]:
            overlap = pairs_by_split[s1] & pairs_by_split[s2]
            assert not overlap, f"Split leakage between {s1} and {s2}: {list(overlap)[:5]}"

    sub = sub.sort_values(["split", "blur", "cells", "sample", "well"]).reset_index(drop=True)
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out_file, index=False)
    return sub


class CellCountDataset(Dataset):
    """Returns (image: FloatTensor[3,H,W], target: FloatTensor[1], meta: dict).

    Grayscale is replicated to 3 channels for ImageNet-pretrained weights.
    Pixels scaled to [0,1], optionally augmented (train only), then normalised
    with ImageNet mean/std.

    Note on rectangular 90-degree rotations: source images are 696x520 (resized to
    384x288, aspect ~4:3). Horizontal and vertical flips (including their composition,
    a 180-degree rotation) preserve the 384x288 geometry for batching without
    aspect-ratio distortion.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        img_size: Tuple[int, int] = (384, 288),  # (width, height)
        augment: bool = False,
        noise_sigma: float = 0.01,
        seed: int = 0,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_size = (int(img_size[0]), int(img_size[1]))  # (W, H)
        self.augment = bool(augment)
        self.noise_sigma = float(noise_sigma)
        if self.noise_sigma > 0.01:
            raise ValueError(f"Forbidden noise_sigma={self.noise_sigma} > 0.01 (Section 9)")
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        with Image.open(row["path"]) as img:
            gray = img.convert("L").resize(self.img_size, Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32) / 255.0

        tensor = torch.from_numpy(arr).unsqueeze(0)  # [1, H, W]

        if self.augment:
            if self.rng.random() < 0.5:
                tensor = torch.flip(tensor, dims=[2])
            if self.rng.random() < 0.5:
                tensor = torch.flip(tensor, dims=[1])
            if self.noise_sigma > 0.0:
                noise_np = self.rng.normal(0.0, self.noise_sigma, size=tensor.shape).astype(np.float32)
                tensor = (tensor + torch.from_numpy(noise_np)).clamp(0.0, 1.0)

        tensor = tensor.repeat(3, 1, 1)  # [3, H, W]
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD

        target = torch.tensor([float(row["cells"])], dtype=torch.float32)
        meta = {
            "path": str(row["path"]),
            "well": str(row["well"]),
            "cells": int(row["cells"]),
            "blur": int(row["blur"]),
            "sample": int(row["sample"]),
            "stain": int(row["stain"]),
            "split": str(row["split"]) if "split" in row else "",
        }
        return tensor, target, meta


def save_sanity_grid(
    splits_df: pd.DataFrame,
    out_path: str = "results/figures/00_sanity.png",
) -> None:
    """Save a 3x3 grid of training images titled with their ground-truth counts."""
    train_df = splits_df[splits_df["split"] == "train"].sort_values(["cells", "sample", "well"])
    if len(train_df) < 9:
        raise ValueError(f"Need at least 9 train images for sanity grid, got {len(train_df)}")

    indices = np.linspace(0, len(train_df) - 1, 9, dtype=int)
    chosen = train_df.iloc[indices]

    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.2))
    for ax, (_, row) in zip(axes.flat, chosen.iterrows()):
        with Image.open(row["path"]) as img:
            arr = np.asarray(img.convert("L"))
        ax.imshow(arr, cmap="magma")
        ax.set_title(
            f"Count: {int(row['cells'])} | {row['well']} F{int(row['blur'])} s{int(row['sample'])}",
            fontsize=10,
        )
        ax.axis("off")

    fig.suptitle("Training Sanity Check (In-Focus F1, Stain w2)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_dataset_summary(df: pd.DataFrame) -> None:
    """Report actual blur levels, cell counts, and combinations per Section 4.3."""
    blurs = sorted(df["blur"].unique().tolist())
    cells = sorted(df["cells"].unique().tolist())
    stains = sorted(df["stain"].unique().tolist())
    samples = sorted(df["sample"].unique().tolist())

    print(f"Total TIF files parsed: {len(df)}")
    print(f"Distinct stains ({len(stains)}): {stains}")
    print(f"Distinct blur levels ({len(blurs)}): {blurs}")
    print(f"Distinct cell counts ({len(cells)}): {cells}")
    print(f"Distinct sample indices ({len(samples)}): {samples}")

    counts_per_blur_stain = df.groupby(["stain", "blur"]).size().unstack(fill_value=0)
    print("\nFiles per (stain, blur):")
    print(counts_per_blur_stain.to_string())

    combo_counts = df.groupby(["blur", "cells", "stain"]).size()
    print(
        f"\nFiles per (blur, cells, stain) min={combo_counts.min()}, "
        f"max={combo_counts.max()}, n_combos={len(combo_counts)}"
    )


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Index BBBC005v1 and generate deterministic splits.")
    parser.add_argument("--image-dir", default="data/BBBC005_v1_images", help="Directory containing TIFs.")
    parser.add_argument("--index", action="store_true", help="Parse all TIF filenames and print distributions.")
    parser.add_argument("--make-splits", action="store_true", help="Create results/splits.csv.")
    parser.add_argument("--sanity-fig", action="store_true", help="Save results/figures/00_sanity.png.")
    parser.add_argument("--splits-out", default="results/splits.csv", help="Output path for splits CSV.")
    parser.add_argument("--sanity-out", default="results/figures/00_sanity.png", help="Output path for sanity grid.")
    parser.add_argument("--stain", type=int, default=2, help="Target stain (default: 2).")
    parser.add_argument("--focus-blur", type=int, default=1, help="In-focus blur level (default: 1).")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not (args.index or args.make_splits or args.sanity_fig):
        args.index = True

    df = index_dataset(args.image_dir)
    if args.index:
        print_dataset_summary(df)

    if args.make_splits or args.sanity_fig:
        splits_df = make_splits(
            df,
            stain=args.stain,
            focus_blur=args.focus_blur,
            seed=args.seed,
            out_path=args.splits_out if args.make_splits else None,
        )
        if args.make_splits:
            print("\nSplit counts:")
            print(splits_df["split"].value_counts().to_string())
            print(f"Saved splits to {args.splits_out}")
        if args.sanity_fig:
            save_sanity_grid(splits_df, out_path=args.sanity_out)
            print(f"Saved sanity grid to {args.sanity_out}")


if __name__ == "__main__":
    main()
