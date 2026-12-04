"""Compute real dataset overview statistics and generate overview charts."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from analysis.load_dataset import DATASET_DIR, PROJECT_ROOT, RESULTS_DIR, load_image_records

CHARTS_DIR = PROJECT_ROOT / "static" / "charts"


def build_dataset_overview() -> dict:
    df = load_image_records()
    valid_df = df[~df["corrupted"]].copy()

    format_counts = {str(k): int(v) for k, v in df["extension"].value_counts().items()}
    mode_counts = {str(k): int(v) for k, v in valid_df["mode"].value_counts().items()}
    total_bytes = int(df["file_size_bytes"].sum())

    overview = {
        "dataset_name": "waterpollution",
        "source_folder": "dataset/waterpollution/original_images",
        "labels_present": False,
        "folder_structure": {
            "type": "Single flat folder (unlabelled)",
            "path": "dataset/waterpollution/original_images/",
            "subfolders": [],
        },
        "total_images": int(len(df)),
        "valid_images": int(len(valid_df)),
        "corrupted_images": int(df["corrupted"].sum()),
        "image_formats": format_counts,
        "color_modes": mode_counts,
        "image_dimensions": {
            "width": {
                "min": int(valid_df["width"].min()),
                "median": float(valid_df["width"].median()),
                "mean": round(float(valid_df["width"].mean()), 2),
                "max": int(valid_df["width"].max()),
            },
            "height": {
                "min": int(valid_df["height"].min()),
                "median": float(valid_df["height"].median()),
                "mean": round(float(valid_df["height"].mean()), 2),
                "max": int(valid_df["height"].max()),
            },
        },
        "image_sizes": {
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "min_kb": round(float(df["file_size_kb"].min()), 2),
            "median_kb": round(float(df["file_size_kb"].median()), 2),
            "mean_kb": round(float(df["file_size_kb"].mean()), 2),
            "max_kb": round(float(df["file_size_kb"].max()), 2),
        },
        "sample_images": df["filename"].head(12).tolist(),
    }
    return overview


def generate_overview_charts(df, overview: dict) -> list[str]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    generated = []

    # 1. Image distribution by format
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=140)
    formats = list(overview["image_formats"].keys())
    counts = list(overview["image_formats"].values())
    colors = ["#0d9488", "#0a3d56", "#10b981", "#06b6d4"][: len(formats)]
    bars = ax.bar(formats, counts, color=colors, edgecolor="#06283d", linewidth=0.8)
    ax.set_title("Water Pollution Dataset — Image Distribution by Format", fontsize=12, fontweight="bold", color="#06283d")
    ax.set_xlabel("File Extension")
    ax.set_ylabel("Number of Images")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, str(count), ha="center", va="bottom", fontweight="bold")
    fig.tight_layout()
    fmt_path = CHARTS_DIR / "overview_format_distribution.png"
    fig.savefig(fmt_path)
    plt.close(fig)
    generated.append(fmt_path.name)

    # 2. Sample images grid (first 9 valid images)
    sample_names = df[~df["corrupted"]]["filename"].head(9).tolist()
    fig, axes = plt.subplots(3, 3, figsize=(9, 8), dpi=130)
    fig.suptitle("Water Pollution Dataset — Sample Images (Unlabelled)", fontsize=13, fontweight="bold", color="#06283d")
    for ax, fname in zip(axes.flat, sample_names):
        with Image.open(DATASET_DIR / fname) as img:
            ax.imshow(img.convert("RGB"))
            ax.set_title(f"{fname}\n({img.size[0]}x{img.size[1]})", fontsize=8.5)
        ax.axis("off")
    for ax in axes.flat[len(sample_names):]:
        ax.axis("off")
    fig.tight_layout()
    sample_path = CHARTS_DIR / "overview_sample_images.png"
    fig.savefig(sample_path)
    plt.close(fig)
    generated.append(sample_path.name)

    return generated


def main():
    df = load_image_records()
    overview = build_dataset_overview()
    charts = generate_overview_charts(df, overview)
    overview["generated_charts"] = charts

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "dataset_overview.json"
    out_json.write_text(json.dumps(overview, indent=2), encoding="utf-8")

    print(json.dumps(overview, indent=2))
    print(f"Saved overview JSON to {out_json}")
    print(f"Generated charts in {CHARTS_DIR}: {charts}")


if __name__ == "__main__":
    main()

