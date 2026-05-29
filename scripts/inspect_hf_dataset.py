from collections import Counter
from datasets import load_dataset, DatasetDict

DATASET_NAME = "TimSchopf/arxiv_categories"

PRIORITY = [
    ("Computer Science", "Computer Science Archive"),
    ("Mathematics", "Mathematics Archive"),
    ("Physics", "Physics Archive"),
    ("Statistics", "Statistics Archive"),
    ("Quantitative Biology", "Quantitative Biology Archive"),
    ("Quantitative Finance", "Quantitative Finance Archive"),
    ("Economics", "Economics Archive"),
    ("Electrical Engineering and Systems Science", "Electrical Engineering and Systems Science"),
]


def iter_categories(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [str(value)]


def map_broad_category(categories):
    values = iter_categories(categories)
    for broad, marker in PRIORITY:
        if any(marker in str(cat) for cat in values):
            return broad
    return None


print(f"Loading dataset: {DATASET_NAME}")
dataset = load_dataset(DATASET_NAME)

print()
print("DATASET OBJECT:")
print(dataset)

if isinstance(dataset, DatasetDict):
    split_names = list(dataset.keys())
else:
    split_names = ["default"]
    dataset = {"default": dataset}

print()
print("SPLITS:")
for split in split_names:
    part = dataset[split]
    print(f"- {split}: rows={len(part)}")
    print("  features:", list(part.features.keys()))

print()
print("FIRST EXAMPLE FROM FIRST SPLIT:")
first_split = split_names[0]
example = dataset[first_split][0]
print("keys:", list(example.keys()))
print("title:", repr(example.get("title", ""))[:300])
print("abstract:", repr(example.get("abstract", ""))[:500])
print("categories:", repr(example.get("categories", ""))[:500])
print("categories type:", type(example.get("categories")).__name__)

raw_category_counter = Counter()
broad_category_counter = Counter()
missing_broad = 0
total_rows = 0

for split in split_names:
    for row in dataset[split]:
        total_rows += 1
        cats = iter_categories(row.get("categories"))
        for cat in cats:
            raw_category_counter[str(cat)] += 1

        broad = map_broad_category(row.get("categories"))
        if broad:
            broad_category_counter[broad] += 1
        else:
            missing_broad += 1

print()
print("TOTAL ROWS:", total_rows)

print()
print("TOP 20 RAW CATEGORY PATHS:")
for cat, count in raw_category_counter.most_common(20):
    print(f"{count:>8}  {cat}")

print()
print("BROAD CATEGORY DISTRIBUTION USING CURRENT MAPPING:")
for cat, count in broad_category_counter.most_common():
    print(f"{count:>8}  {cat}")

print()
print("ROWS WITHOUT BROAD CATEGORY:", missing_broad)
