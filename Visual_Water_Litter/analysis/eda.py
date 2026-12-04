"""Exploratory Data Analysis (EDA) on the actual water pollution image dataset."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from analysis.load_dataset import DATASET_DIR, PROJECT_ROOT, RESULTS_DIR, load_image_records

CHARTS_DIR = PROJECT_ROOT / "static" / "charts"
sns.set_theme(style="whitegrid", palette="crest")


def compute_pixel_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute real brightness and mean RGB channel values per image."""
    brightness_vals = []
    mean_r_vals = []
    mean_g_vals = []
    mean_b_vals = []

    for _, row in df.iterrows():
        if row["corrupted"]:
            brightness_vals.append(np.nan)
            mean_r_vals.append(np.nan)
            mean_g_vals.append(np.nan)
            mean_b_vals.append(np.nan)
            continue

        img_path = DATASET_DIR / row["filename"]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            # Downsample to 128x128 for fast, consistent channel statistics
            thumb = rgb_img.resize((128, 128), Image.Resampling.BILINEAR)
            arr = np.asarray(thumb, dtype=np.float32)
            mean_r = float(arr[:, :, 0].mean())
            mean_g = float(arr[:, :, 1].mean())
            mean_b = float(arr[:, :, 2].mean())
            # ITU-R BT.601 luminance
            lum = float((0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).mean())

            mean_r_vals.append(round(mean_r, 2))
            mean_g_vals.append(round(mean_g, 2))
            mean_b_vals.append(round(mean_b, 2))
            brightness_vals.append(round(lum, 2))

    enriched = df.copy()
    enriched["brightness"] = brightness_vals
    enriched["mean_r"] = mean_r_vals
    enriched["mean_g"] = mean_g_vals
    enriched["mean_b"] = mean_b_vals
    return enriched


def generate_eda_charts(df: pd.DataFrame) -> list[str]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    valid = df[~df["corrupted"]].copy()
    charts = []

    # 1. Format distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=140)
    order = valid["extension"].value_counts().index.tolist()
    sns.countplot(data=valid, x="extension", order=order, hue="extension", legend=False, palette="viridis", ax=ax)
    ax.set_title("EDA: Image Format Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Image Format")
    ax.set_ylabel("Count")
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    p1 = CHARTS_DIR / "eda_format_distribution.png"
    fig.savefig(p1)
    plt.close(fig)
    charts.append(p1.name)

    # 2. Dimensions scatter (Width vs Height)
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=140)
    sns.scatterplot(data=valid, x="width", y="height", hue="extension", alpha=0.8, s=55, ax=ax)
    ax.set_title("EDA: Image Dimensions (Width vs Height)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    fig.tight_layout()
    p2 = CHARTS_DIR / "eda_dimensions_scatter.png"
    fig.savefig(p2)
    plt.close(fig)
    charts.append(p2.name)

    # 3. Width & Height distribution
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=140)
    sns.histplot(valid["width"], bins=24, kde=True, color="#0d9488", ax=axes[0])
    axes[0].set_title("Width Distribution (px)", fontweight="bold")
    axes[0].set_xlabel("Width (px)")
    sns.histplot(valid["height"], bins=24, kde=True, color="#0a3d56", ax=axes[1])
    axes[1].set_title("Height Distribution (px)", fontweight="bold")
    axes[1].set_xlabel("Height (px)")
    fig.suptitle("EDA: Image Width and Height Distributions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p3 = CHARTS_DIR / "eda_width_height_distribution.png"
    fig.savefig(p3)
    plt.close(fig)
    charts.append(p3.name)

    # 4. File size analysis
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=140)
    sns.histplot(valid["file_size_kb"], bins=28, kde=True, color="#10b981", ax=axes[0])
    axes[0].set_title("File Size Distribution (KB)", fontweight="bold")
    axes[0].set_xlabel("File Size (KB)")
    sns.boxplot(data=valid, x="extension", y="file_size_kb", hue="extension", legend=False, palette="crest", ax=axes[1])
    axes[1].set_title("File Size by Format (KB)", fontweight="bold")
    axes[1].set_xlabel("Format")
    axes[1].set_ylabel("File Size (KB)")
    fig.suptitle("EDA: Image File Size Analysis", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p4 = CHARTS_DIR / "eda_filesize_distribution.png"
    fig.savefig(p4)
    plt.close(fig)
    charts.append(p4.name)

    # 5. Brightness analysis
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=140)
    sns.histplot(valid["brightness"].dropna(), bins=24, kde=True, color="#0891b2", ax=ax)
    mean_b = float(valid["brightness"].mean())
    ax.axvline(mean_b, color="#e11d48", linestyle="--", linewidth=1.6, label=f"Mean = {mean_b:.1f}")
    ax.set_title("EDA: Mean Image Brightness Distribution (0–255)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Luminance (BT.601)")
    ax.set_ylabel("Number of Images")
    ax.legend()
    fig.tight_layout()
    p5 = CHARTS_DIR / "eda_brightness_distribution.png"
    fig.savefig(p5)
    plt.close(fig)
    charts.append(p5.name)

    # 6. RGB channel analysis
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=140)
    rgb_melted = valid[["mean_r", "mean_g", "mean_b"]].rename(
        columns={"mean_r": "Red", "mean_g": "Green", "mean_b": "Blue"}
    ).melt(var_name="Channel", value_name="Mean Intensity")
    sns.boxplot(
        data=rgb_melted,
        x="Channel",
        y="Mean Intensity",
        hue="Channel",
        legend=False,
        palette={"Red": "#ef4444", "Green": "#10b981", "Blue": "#0284c7"},
        ax=ax,
    )
    ax.set_title("EDA: RGB Channel Intensity Distribution Across Dataset", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Channel Pixel Value (0–255)")
    fig.tight_layout()
    p6 = CHARTS_DIR / "eda_rgb_channel_analysis.png"
    fig.savefig(p6)
    plt.close(fig)
    charts.append(p6.name)

    # 7. Sample image visualization (evenly spaced across dataset)
    indices = np.linspace(0, len(valid) - 1, 9, dtype=int)
    samples = valid.iloc[indices]
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 8.5), dpi=130)
    fig.suptitle("EDA: Representative Sample Images Across Dataset", fontsize=13, fontweight="bold")
    for ax, (_, row) in zip(axes.flat, samples.iterrows()):
        with Image.open(DATASET_DIR / row["filename"]) as img:
            ax.imshow(img.convert("RGB"))
            ax.set_title(
                f"{row['filename']}\n{int(row['width'])}x{int(row['height'])} | {row['file_size_kb']:.1f} KB",
                fontsize=8.2,
            )
        ax.axis("off")
    fig.tight_layout()
    p7 = CHARTS_DIR / "eda_sample_images.png"
    fig.savefig(p7)
    plt.close(fig)
    charts.append(p7.name)

    return charts


def build_eda_summary(df: pd.DataFrame, charts: list[str]) -> dict:
    valid = df[~df["corrupted"]]
    fmt_counts = {str(k): int(v) for k, v in valid["extension"].value_counts().items()}
    observations = [
        f"Total valid images analyzed: {len(valid)} (corrupted: {int(df['corrupted'].sum())}) stored in a single unlabelled folder.",
        f"Format breakdown: " + ", ".join(f"{k}: {v}" for k, v in fmt_counts.items()) + ".",
        (
            f"Image widths span {int(valid['width'].min())}–{int(valid['width'].max())} px "
            f"(median {valid['width'].median():.0f} px) and heights span "
            f"{int(valid['height'].min())}–{int(valid['height'].max())} px "
            f"(median {valid['height'].median():.0f} px), indicating heterogeneous resolutions "
            "that require resizing/normalization prior to neural network ingestion."
        ),
        (
            f"File sizes range from {valid['file_size_kb'].min():.1f} KB to "
            f"{valid['file_size_kb'].max():.1f} KB (median {valid['file_size_kb'].median():.1f} KB, "
            f"total {valid['file_size_bytes'].sum() / (1024 * 1024):.2f} MB)."
        ),
        (
            f"Mean grayscale brightness averages {valid['brightness'].mean():.2f} "
            f"(std {valid['brightness'].std():.2f}, range {valid['brightness'].min():.1f}–{valid['brightness'].max():.1f})."
        ),
        (
            f"Channel means across the dataset are Red={valid['mean_r'].mean():.2f}, "
            f"Green={valid['mean_g'].mean():.2f}, Blue={valid['mean_b'].mean():.2f}."
        ),
    ]

    summary = {
        "total_images": int(len(df)),
        "valid_images": int(len(valid)),
        "formats": fmt_counts,
        "width_stats": {
            "min": int(valid["width"].min()),
            "median": float(valid["width"].median()),
            "mean": round(float(valid["width"].mean()), 2),
            "max": int(valid["width"].max()),
        },
        "height_stats": {
            "min": int(valid["height"].min()),
            "median": float(valid["height"].median()),
            "mean": round(float(valid["height"].mean()), 2),
            "max": int(valid["height"].max()),
        },
        "file_size_kb_stats": {
            "min": round(float(valid["file_size_kb"].min()), 2),
            "median": round(float(valid["file_size_kb"].median()), 2),
            "mean": round(float(valid["file_size_kb"].mean()), 2),
            "max": round(float(valid["file_size_kb"].max()), 2),
        },
        "brightness_stats": {
            "min": round(float(valid["brightness"].min()), 2),
            "median": round(float(valid["brightness"].median()), 2),
            "mean": round(float(valid["brightness"].mean()), 2),
            "std": round(float(valid["brightness"].std()), 2),
            "max": round(float(valid["brightness"].max()), 2),
        },
        "rgb_channel_means": {
            "red": round(float(valid["mean_r"].mean()), 2),
            "green": round(float(valid["mean_g"].mean()), 2),
            "blue": round(float(valid["mean_b"].mean()), 2),
        },
        "charts": charts,
        "observations": observations,
    }
    return summary


def main():
    df = load_image_records()
    enriched = compute_pixel_metrics(df)
    charts = generate_eda_charts(enriched)
    summary = build_eda_summary(enriched, charts)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(RESULTS_DIR / "eda_image_metrics.csv", index=False)
    (RESULTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = ["# Exploratory Data Analysis Observations", ""]
    for obs in summary["observations"]:
        md_lines.append(f"- {obs}")
    (RESULTS_DIR / "eda_observations.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("EDA complete. Generated charts:")
    for c in charts:
        print(f" - static/charts/{c}")
    print("\nObservations:")
    for obs in summary["observations"]:
        print(f" * {obs}")


if __name__ == "__main__":
    main()

