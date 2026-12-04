"""Load and inspect all original water pollution dataset images without inventing labels."""

from pathlib import Path
import pandas as pd
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "waterpollution" / "original_images"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def load_image_records(dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    """Scan dataset_dir and return a DataFrame with real image metadata."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    records = []
    for file_path in sorted(dataset_dir.iterdir(), key=lambda p: p.name.lower()):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        size_bytes = file_path.stat().st_size
        width = height = None
        pil_format = mode = None
        corrupted = False

        try:
            with Image.open(file_path) as img:
                width, height = img.size
                pil_format = img.format
                mode = img.mode
        except (UnidentifiedImageError, OSError):
            corrupted = True

        records.append(
            {
                "filename": file_path.name,
                "relative_path": f"dataset/waterpollution/original_images/{file_path.name}",
                "extension": ext.lstrip(".").upper(),
                "pil_format": pil_format or "UNKNOWN",
                "mode": mode or "UNKNOWN",
                "width": width,
                "height": height,
                "aspect_ratio": round(width / height, 4) if width and height else None,
                "megapixels": round((width * height) / 1_000_000, 4) if width and height else None,
                "file_size_bytes": size_bytes,
                "file_size_kb": round(size_bytes / 1024, 2),
                "corrupted": corrupted,
            }
        )

    return pd.DataFrame(records)


def save_metadata_csv(df: pd.DataFrame, output_path: Path | None = None) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (RESULTS_DIR / "dataset_metadata.csv")
    df.to_csv(target, index=False)
    return target


def main():
    df = load_image_records()
    csv_path = save_metadata_csv(df)
    print(f"Loaded {len(df)} images from {DATASET_DIR}")
    print(f"Corrupted images: {int(df['corrupted'].sum())}")
    print("Extension counts:")
    print(df["extension"].value_counts().to_string())
    print(f"Saved metadata CSV to {csv_path}")


if __name__ == "__main__":
    main()

