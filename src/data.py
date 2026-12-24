"""Download official ROCOv2 files and construct one record per paired image/caption."""
from pathlib import Path
import hashlib
import urllib.request
import zipfile
import shutil
import json
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

BASE = "https://zenodo.org/records/10821435/files/"
# Official published checksums for the valid-partition files.
MD5 = {
    "valid_images.zip": "b3f8f2f21b7ede52941955c41fe4ab76",
    "valid_captions.csv": "509f612ccd1b27db38692e02f6f8ba17",
    "valid_concepts_manual.csv": "5123f0e643270dc1a861c8be19fba415",
    "license_information.csv": "65f21bc4620778259b530a2c033cd4e7",
    "cui_mapping.csv": "b12e7e3627b599b18c68dd3091294ef6",
}
TARGET_CUI = "C0040405"  # CT (verify in official CUI mapping)
SEED = 42

def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()

def download(name, folder="data/raw"):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if path.exists() and checksum(path) == MD5[name]:
        return path
    temp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {name} ...", flush=True)
    try:
        req = urllib.request.Request(BASE + name + "?download=1",
                                     headers={"User-Agent": "ROCOv2-portfolio-research/1.0"})
        with urllib.request.urlopen(req, timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if checksum(temp) != MD5[name]:
            raise ValueError(f"Checksum mismatch: {name}; check source version.")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path

def read_schema(path, columns):
    # The data paper specifies the CSV column order. Detect a missing header
    # rather than discard the first record silently.
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if len(df.columns) != len(columns):
        raise ValueError(f"{path}: unexpected columns {list(df.columns)}")
    first = str(df.columns[0]).lower()
    if first.endswith((".jpg", ".jpeg", ".png")) or first.startswith("rocov2_") or (
            first.startswith("c") and first[1:].isdigit()):
        df = pd.read_csv(path, header=None, dtype=str, keep_default_na=False,
                         encoding="utf-8-sig")
    df.columns = columns
    return df

def stem(value):
    return Path(str(value)).stem

def split_groups(frame, seed=SEED):
    """Custom 60/20/20 split, grouped by article; no PMCID crosses partitions."""
    for offset in range(200):
        outer = GroupShuffleSplit(n_splits=1, test_size=.40, random_state=seed+offset)
        tr, hold = next(outer.split(frame, groups=frame.pmcid))
        sub = frame.iloc[hold]
        inner = GroupShuffleSplit(n_splits=1, test_size=.50, random_state=seed+offset)
        va, te = next(inner.split(sub, groups=sub.pmcid))
        parts = [frame.iloc[tr], sub.iloc[va], sub.iloc[te]]
        # Both classes in every partition; no performance-based split selection.
        if all(p.target_ct.nunique() == 2 and len(p) >= 5 for p in parts):
            result = frame.copy()
            result["split"] = ""
            for part, label in zip(parts, ["train","validation","test"]):
                result.loc[part.index, "split"] = label
            sets = [set(p.pmcid) for p in parts]
            assert not any(sets[i] & sets[j] for i in range(3) for j in range(i+1,3))
            return result
    raise ValueError("Unable to create class-diverse grouped splits. Increase sample size.")

def prepare_data(n=600, root="data", seed=SEED):
    """Use the published valid partition for a small, custom teaching experiment."""
    if n < 100:
        raise ValueError("Choose at least 100 records.")
    root = Path(root); raw = root/"raw"; out = root/"sample"; out.mkdir(parents=True, exist_ok=True)
    paths = {name: download(name, raw) for name in MD5}
    cap = read_schema(paths["valid_captions.csv"], ["filename","caption"])
    concepts = read_schema(paths["valid_concepts_manual.csv"], ["filename","cuis"])
    lic = read_schema(paths["license_information.csv"], ["filename","pmcid","attribution","article_url"])
    mapping = read_schema(paths["cui_mapping.csv"], ["cui","name"])
    name_map = dict(zip(mapping.cui, mapping.name))
    print("Target concept:", TARGET_CUI, name_map.get(TARGET_CUI))
    if TARGET_CUI not in name_map:
        raise ValueError("CT target CUI missing from mapping; investigate source schema.")
    for table in [cap, concepts, lic]:
        table["image_id"] = table["filename"].map(stem)
    cap = cap[["image_id","caption"]].drop_duplicates("image_id")
    concepts = concepts[["image_id","cuis"]].drop_duplicates("image_id")
    lic = lic[["image_id","pmcid","attribution","article_url"]].drop_duplicates("image_id")
    df = cap.merge(concepts, on="image_id", validate="one_to_one").merge(
        lic, on="image_id", validate="one_to_one")
    # Keep sourced items only; exact source per image is displayed in the app.
    df = df[(df.caption.str.strip()!="") & (df.cuis.str.strip()!="") &
            (df.pmcid.str.strip()!="") & (df.attribution.str.strip()!="") &
            df.article_url.str.startswith(("https://","http://"))].copy()
    df["cui_list"] = df.cuis.map(lambda x: [s.strip() for s in x.split(";") if s.strip()])
    df["concept_names"] = df.cui_list.map(lambda xs: "; ".join(name_map.get(x,x) for x in xs))
    df["target_ct"] = df.cui_list.map(lambda xs: int(TARGET_CUI in xs))
    rows = []
    with zipfile.ZipFile(paths["valid_images.zip"]) as z:
        members = {stem(p): p for p in z.namelist()
                   if p.lower().endswith((".jpg",".jpeg",".png"))}
        df = df[df.image_id.isin(members)].sample(frac=1, random_state=seed)
        for record in df.to_dict("records"):
            if len(rows) >= n:
                break
            member = members[record["image_id"]]
            # Copy only the matched image bytes. No untrusted archive extraction.
            dest = out / (record["image_id"] + Path(member).suffix.lower())
            try:
                with z.open(member) as f, dest.open("wb") as g:
                    shutil.copyfileobj(f,g)
                with Image.open(dest) as im:
                    width,height = im.size
                    im.verify()
            except (OSError, ValueError):
                dest.unlink(missing_ok=True); continue
            record.update(image_path=str(dest.relative_to(root)), width=width, height=height)
            rows.append(record)
    if len(rows) < n:
        raise ValueError(f"Only {len(rows)} suitable images available; requested {n}.")
    frame = split_groups(pd.DataFrame(rows).reset_index(drop=True), seed)
    frame = frame.drop(columns=["cui_list"])
    frame.to_csv(root/"manifest.csv", index=False)
    (root/"dataset_info.json").write_text(json.dumps({
        "source":"https://doi.org/10.5281/zenodo.10821435",
        "source_partition":"valid", "seed":seed, "n":len(frame),
        "custom_split":"article-grouped 60/20/20", "target":TARGET_CUI,
        "target_name":name_map[TARGET_CUI], "checksums":MD5,
    }, indent=2))
    print(frame.groupby("split").target_ct.agg(["size","sum"]))
    return frame
