import csv
import hashlib
import json

def key(row):
    return row["run_id"], row["sample_id"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_dataset(manifest, splits):
    # Verify that the splits belong to this manifest.
    meta = splits.with_suffix(".meta.json")

    if meta.exists():
        expected = json.loads(
            meta.read_text()
        ).get("manifest_sha256")

        actual = hashlib.sha256(
            manifest.read_bytes()
        ).hexdigest()

        if expected and expected != actual:
            raise ValueError(
                "Split was generated from a different manifest."
            )

    rows = read_csv(manifest)
    index = {key(r): r for r in rows}

    if len(index) != len(rows):
        raise ValueError("Duplicate manifest keys.")

    data = {
        s: [] for s in ("train", "val", "test")
    }

    seen = set()
    photo_splits = {}

    for r in read_csv(splits):

        k, split = key(r), r["split"]

        if k in seen or k not in index:
            raise ValueError(
                f"Duplicate or unknown split key: {k}"
            )

        seen.add(k)

        # Exclude spatial safety-gap samples.
        if split == "gap":
            continue

        if split not in data:
            raise ValueError(
                f"Unexpected split: {split}"
            )

        m = {
            **index[k],
            "split": split,
            "dedup_weight": float(r["dedup_weight"]),
        }

        # Check that a photo does not cross splits.
        photo = (m["seq"], m["frame"])

        if (
            photo in photo_splits
            and photo_splits[photo] != split
        ):
            raise ValueError(
                f"Photo crosses splits: {photo}"
            )

        photo_splits[photo] = split

        data[split].append(m)

    return data