import os
import re

import pandas as pd
from datasets import load_dataset

CATEGORY_PRIORITY = [
    ("Computer Science", "Computer Science Archive"),
    ("Mathematics", "Mathematics Archive"),
    ("Physics", "Physics Archive"),
    ("Statistics", "Statistics Archive"),
    ("Quantitative Biology", "Quantitative Biology Archive"),
    ("Quantitative Finance", "Quantitative Finance Archive"),
    ("Economics", "Economics Archive"),
    (
        "Electrical Engineering and Systems Science",
        "Electrical Engineering and Systems Science",
    ),
]


def _clean_text(value: str) -> str:
    value = value.replace("\r", " ").replace("\n", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _normalize_categories(categories) -> list[str]:
    if categories is None:
        return []
    if isinstance(categories, list):
        return [str(item) for item in categories]
    if isinstance(categories, str):
        return [categories]
    return [str(categories)]


def _map_category(categories: list[str]) -> str | None:
    for label, needle in CATEGORY_PRIORITY:
        if any(needle in category for category in categories):
            return label
    return None


def main() -> None:
    dataset = load_dataset("TimSchopf/arxiv_categories")

    if isinstance(dataset, dict):
        frames = [dataset[split].to_pandas() for split in dataset.keys()]
        df = pd.concat(frames, ignore_index=True)
    else:
        df = dataset.to_pandas()

    loaded_count = len(df)

    df = df[["title", "abstract", "categories"]].copy()
    df["categories"] = df["categories"].apply(_normalize_categories)
    df["category"] = df["categories"].apply(_map_category)

    df = df.dropna(subset=["title", "abstract", "category"])
    df["title"] = df["title"].astype(str).apply(_clean_text)
    df["abstract"] = df["abstract"].astype(str).apply(_clean_text)

    df = df.dropna(subset=["title", "abstract", "category"])
    df = df[(df["title"] != "") & (df["abstract"] != "")]
    df = df.drop_duplicates(subset=["title", "abstract"])

    prepared_count = len(df)

    samples = []
    for category, group in df.groupby("category"):
        limit = min(5000, len(group))
        samples.append(group.sample(n=limit, random_state=42))

    df_final = pd.concat(samples, ignore_index=True) if samples else df.iloc[:0].copy()
    final_count = len(df_final)

    distribution = df_final["category"].value_counts().to_dict()

    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "arxiv_dataset.csv")

    df_final[["title", "abstract", "category"]].to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    print(f"Loaded rows: {loaded_count}")
    print(f"Prepared rows (before sampling): {prepared_count}")
    print(f"Final rows (after sampling): {final_count}")
    print("Category distribution:")
    for key, value in distribution.items():
        print(f"  {key}: {value}")
    print(f"Output file: {output_path}")


if __name__ == "__main__":
    main()
