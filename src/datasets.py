"""Loading of each raw dataset into image/annotation records (originals are never modified)."""
from __future__ import annotations

import glob
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageOps

from .categories import category_id
from .utils import DATASET, ROOT, load_config, p

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _image_info(path: Path) -> dict:
    """Stored (raw) size, EXIF orientation and displayed size; never alters the file."""
    info = {"readable": True, "error": None}
    try:
        with Image.open(path) as im:
            info["format"] = im.format
            info["mode"] = im.mode
            info["stored_width"], info["stored_height"] = im.size
            try:
                orient = im.getexif().get(0x0112, 1)
            except Exception:
                orient = 1
            info["exif_orientation"] = int(orient) if orient else 1
            im.load()  # full decode to detect truncation/corruption
            disp = ImageOps.exif_transpose(im)
            info["width"], info["height"] = disp.size
    except Exception as e:  # corrupted / unreadable
        info.update(readable=False, error=repr(e), width=None, height=None, exif_orientation=None)
    return info


def _parse_yolo(txt: Path) -> tuple[list[list[str]], list[str]]:
    rows, problems = [], []
    if not txt.exists():
        return rows, ["missing_label_file"]
    text = txt.read_text()
    if text and not text.endswith("\n"):
        problems.append("no_trailing_newline")
    for ln in text.splitlines():
        if ln.strip():
            rows.append(ln.split())
    return rows, problems


def load_cotton(cfg: dict | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """Cotton Insect Image Dataset (Zenodo 17579307): images/{train,val,test} + YOLO labels + data_config.yaml.

    The YOLO index k refers to ``names[k]`` of data_config.yaml (a permutation of "0".."18"); the class number in the
    file name (``*_class_<n>_*``) is cross-checked against it. The authors' split is recorded as ``original_split``
    but not used: the protocol's grouped 70/10/20 split is applied as for every dataset."""
    import re

    import yaml

    cfg = cfg or load_config()
    root = p(cfg["dataset_info"]["raw"])
    names = [str(n) for n in yaml.safe_load(open(root / "data_config.yaml"))["names"]]
    images, anns, issues = [], [], []
    for split in ["train", "val", "test"]:
        for f in sorted(x for x in (root / "images" / split).iterdir() if x.suffix.lower() in IMG_EXT):
            stem = f.stem
            info = _image_info(f)
            lab = root / "labels" / split / f"{stem}.txt"
            rows, probs = _parse_yolo(lab)
            img = {"original_image_id": stem, "original_split": split, "file_name": str(f.relative_to(ROOT)),
                   "label_file": str(lab.relative_to(ROOT)) if lab.exists() else None,
                   "annotation_format": "YOLO (class cx cy w h, normalized); class index -> data_config.yaml names",
                   **info}
            images.append(img)
            for pr in probs:
                issues.append({"original_image_id": stem, "issue": pr})
            m = re.search(r"class_(\d+)_", stem)
            for k, r in enumerate(rows):
                if len(r) != 5:
                    issues.append({"original_image_id": stem, "issue": f"bad_yolo_row_len_{len(r)}", "detail": " ".join(r)})
                    continue
                idx = int(float(r[0]))
                name = names[idx]
                if m is None or m.group(1) != name:
                    issues.append({"original_image_id": stem, "issue": "filename_class_mismatch",
                                   "detail": f"yolo_index={idx} name={name} file={stem}"})
                cx, cy, w, h = map(float, r[1:])
                W, H = info["width"], info["height"]
                anns.append({
                    "original_image_id": stem, "original_annotation_id": f"{stem}:{k}",
                    "original_class": name, "original_class_name": f"yolo index {idx} -> name {name}",
                    "category_id": category_id(name),
                    "bbox_original": [cx, cy, w, h], "bbox_original_format": "yolo_cxcywh_normalized",
                    "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H],
                })
    return images, anns, issues


def load_insect12c(cfg: dict | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    cfg = cfg or load_config()
    root = p(cfg["dataset_info"]["raw"])
    classes = p(cfg["dataset_info"]["classes_file"]).read_text().split()
    images, anns, issues = [], [], []
    img_files = sorted(
        (Path(x) for x in glob.glob(str(root / "*" / "*")) if Path(x).suffix.lower() in IMG_EXT),
        key=lambda x: int("".join(c for c in x.stem if c.isdigit()) or 0),
    )
    for f in img_files:
        stem = f.stem
        info = _image_info(f)
        xml = f.with_suffix(".xml")
        txt = f.with_suffix(".txt")
        alt_txt = f.parent / f"{stem}.xml.txt"
        if not txt.exists() and alt_txt.exists():
            issues.append({"original_image_id": stem,
                           "issue": "yolo_label_misnamed", "detail": alt_txt.name})
            txt = alt_txt
        img = {
            "original_image_id": stem,
            "file_name": str(f.relative_to(ROOT)),
            "label_file": str(xml.relative_to(ROOT)) if xml.exists() else None,
            "annotation_format": "Pascal VOC XML (LabelImg); YOLO txt duplicate",
            **info,
        }
        images.append(img)
        if not xml.exists():
            issues.append({"original_image_id": stem, "issue": "missing_xml"})
            continue
        r = ET.parse(xml).getroot()
        sz = r.find("size")
        xw, xh = int(sz.find("width").text), int(sz.find("height").text)
        img["xml_width"], img["xml_height"] = xw, xh
        if info["readable"] and (xw, xh) != (info["width"], info["height"]):
            issues.append({"original_image_id": stem, "issue": "xml_size_mismatch",
                           "detail": f"xml={xw}x{xh} file={info['width']}x{info['height']}"})
        xml_objs = []
        for k, o in enumerate(r.findall("object")):
            name = o.find("name").text.strip()
            bb = o.find("bndbox")
            x1, y1, x2, y2 = (float(bb.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax"))
            xml_objs.append((name, x1, y1, x2, y2))
            anns.append({
                "original_image_id": stem,
                "original_annotation_id": f"{stem}:{k}",
                "original_class": name,
                "original_class_name": name,
                "category_id": category_id(name),
                "bbox_original": [x1, y1, x2, y2],
                "bbox_original_format": "voc_xyxy_pixels",
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "difficult": int(o.findtext("difficult", "0") or 0),
                "truncated": int(o.findtext("truncated", "0") or 0),
            })
        # cross-check the duplicate YOLO txt against the XML
        rows, _ = _parse_yolo(txt)
        if len(rows) != len(xml_objs):
            issues.append({"original_image_id": stem, "issue": "txt_xml_count_mismatch",
                           "detail": f"txt={len(rows)} xml={len(xml_objs)}"})
        else:
            for row, (name, x1, y1, x2, y2) in zip(rows, xml_objs):
                cid, cx, cy, w, h = int(row[0]), *map(float, row[1:5])
                tname = classes[cid] if cid < len(classes) else f"UNKNOWN_{cid}"
                dx = max(abs(cx * xw - (x1 + x2) / 2), abs(cy * xh - (y1 + y2) / 2),
                         abs(w * xw - (x2 - x1)), abs(h * xh - (y2 - y1)))
                if tname != name or dx > 2.0:
                    issues.append({"original_image_id": stem,
                                   "issue": "txt_xml_content_mismatch",
                                   "detail": f"xml={name} txt={tname} max_abs_px_diff={dx:.1f}"})
    return images, anns, issues


def load_wheat(cfg: dict | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """Wheat Coccinellid (Mendeley 10.17632/j9735xjspw.1): a Roboflow YOLO export, train/{images,labels}, one class "0".

    File names are ``Wheat_Coccin_<NNNN>_jpg.rf.<hash>.jpg``; the original id keeps ``Wheat_Coccin_<NNNN>`` (the
    Roboflow suffix is dropped). Images whose label file is empty are kept as negative images (no objects)."""
    import re

    cfg = cfg or load_config()
    root = p(cfg["dataset_info"]["raw"])
    images, anns, issues = [], [], []
    files = sorted((x for x in (root / "images").iterdir() if x.suffix.lower() in IMG_EXT),
                   key=lambda x: int(re.search(r"Coccin_(\d+)", x.name).group(1)))
    for f in files:
        oid = re.sub(r"_jpg\.rf\..*$", "", f.stem)
        info = _image_info(f)
        lab = root / "labels" / f"{f.stem}.txt"
        rows, probs = _parse_yolo(lab)
        images.append({"original_image_id": oid, "file_name": str(f.relative_to(ROOT)),
                       "label_file": str(lab.relative_to(ROOT)) if lab.exists() else None,
                       "annotation_format": "YOLO (class cx cy w h, normalized), Roboflow export", **info})
        for pr in probs:
            if pr != "no_trailing_newline":
                issues.append({"original_image_id": oid, "issue": pr})
        for k, r in enumerate(rows):
            if len(r) != 5:
                issues.append({"original_image_id": oid, "issue": f"bad_yolo_row_len_{len(r)}", "detail": " ".join(r)})
                continue
            cx, cy, w, h = map(float, r[1:])
            W, H = info["width"], info["height"]
            anns.append({
                "original_image_id": oid, "original_annotation_id": f"{oid}:{k}",
                "original_class": r[0], "original_class_name": "Coccinellidae (class 0)",
                "category_id": category_id(r[0]),
                "bbox_original": [cx, cy, w, h], "bbox_original_format": "yolo_cxcywh_normalized",
                "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H],
            })
    return images, anns, issues


PREFIX = {"insect12c": "I12C", "cotton": "COT", "wheat": "WHT"}


def assign_global_ids(images: list[dict], anns: list[dict]) -> None:
    """Global ids: images 1..N in loader order (sorted by original id); annotations 1..M."""
    key = {}
    for gid, im in enumerate(images, start=1):
        im["id"] = gid
        im["global_image_id"] = f"{PREFIX[DATASET]}_{im['original_image_id']}"
        key[im["original_image_id"]] = gid
    for aid, a in enumerate(anns, start=1):
        a["id"] = aid
        a["image_id"] = key[a["original_image_id"]]
    assert len({im["global_image_id"] for im in images}) == len(images)
    assert len({a["id"] for a in anns}) == len(anns)


def load_all(cfg: dict | None = None):
    cfg = cfg or load_config()
    images, anns, issues = {"insect12c": load_insect12c, "cotton": load_cotton, "wheat": load_wheat}[DATASET](cfg)
    assign_global_ids(images, anns)
    return images, anns, issues
