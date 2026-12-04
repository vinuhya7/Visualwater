# Exploratory Data Analysis Observations

- Total valid images analyzed: 295 (corrupted: 1) stored in a single unlabelled folder.
- Format breakdown: JPG: 268, PNG: 17, JPEG: 7, WEBP: 3.
- Image widths span 250–8256 px (median 1024 px) and heights span 160–5183 px (median 639 px), indicating heterogeneous resolutions that require resizing/normalization prior to neural network ingestion.
- File sizes range from 9.2 KB to 14237.3 KB (median 155.3 KB, total 157.81 MB).
- Mean grayscale brightness averages 118.38 (std 27.38, range 38.0–227.5).
- Channel means across the dataset are Red=113.85, Green=121.05, Blue=116.55.
