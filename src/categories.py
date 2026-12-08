"""Category vocabulary of the active dataset (see src.utils.DATASET).

Category ids are contiguous and 0-based. The same ids are used as YOLO class indices and as COCO ``category_id`` in
every annotation/prediction file produced for that dataset. Datasets are never merged, so no cross-dataset
harmonization is needed: each original class maps to exactly one category.

  * INSECT12C: names from the dataset's classes.txt / Pascal-VOC <name> tags (Portuguese stage suffixes translated).
    Developmental stages (adult / nymph) are kept as separate categories, as in the original dataset.
  * Wheat Coccinellid: a single category (coccinellids, i.e. lady beetles); species are not annotated.
  * Cotton: the release ships only numeric class names ("0".."18") in data_config.yaml; the YOLO index k refers to
    names[k] (a permutation of the numbers), which matches the class number embedded in every file name. Categories
    are called "class_<number>" internally; readable names (NAME/SHORT/DISPLAY) come from the first author's code
    (see the Cotton block below).
"""
from __future__ import annotations

from .utils import DATASET

# ----------------------------------------------------------------------------------------------------- INSECT12C
INSECT12C_NAME_TO_CLASS = {
    "Euschistus_heros_adulto": "Euschistus heros (adult)",
    "Euschistus_heros_ninfa": "Euschistus heros (nymph)",
    "Diabrotica_speciosa": "Diabrotica speciosa",
    "Spodoptera_albula": "Spodoptera albula",
    "Gastropoda": "Gastropoda",
    "Nezara_viridula_adulto": "Nezara viridula (adult)",
    "Coccinellidae": "Coccinellidae",
    "Anticarsia_gemmatalis": "Anticarsia gemmatalis",
    "Edessa_meditabunda": "Edessa meditabunda",
    "Lagria_villosa": "Lagria villosa",
    "Rhammatocerus_schistocercoides": "Rhammatocerus schistocercoides",
    "Nezara_viridula_ninfa": "Nezara viridula (nymph)",
}
_I12C_CLASSES = [
    "Euschistus heros (adult)", "Euschistus heros (nymph)", "Diabrotica speciosa", "Spodoptera albula", "Gastropoda",
    "Nezara viridula (adult)", "Coccinellidae", "Anticarsia gemmatalis", "Edessa meditabunda", "Lagria villosa",
    "Rhammatocerus schistocercoides", "Nezara viridula (nymph)",
]
_I12C_SHORT = {
    "Euschistus heros (adult)": "E. heros (A)", "Euschistus heros (nymph)": "E. heros (N)",
    "Diabrotica speciosa": "D. speciosa", "Spodoptera albula": "S. albula", "Gastropoda": "Gastropoda",
    "Nezara viridula (adult)": "N. viridula (A)", "Coccinellidae": "Coccinellidae", "Anticarsia gemmatalis": "A. gemmatalis",
    "Edessa meditabunda": "E. meditabunda", "Lagria villosa": "L. villosa",
    "Rhammatocerus schistocercoides": "R. schistocercoides", "Nezara viridula (nymph)": "N. viridula (N)",
}
# display names for figures: genus/species in italics; family/higher taxa in roman
_I12C_DISPLAY = {
    "Euschistus heros (adult)": r"$\it{Euschistus\ heros}$ (adult)",
    "Euschistus heros (nymph)": r"$\it{Euschistus\ heros}$ (nymph)",
    "Diabrotica speciosa": r"$\it{Diabrotica\ speciosa}$",
    "Spodoptera albula": r"$\it{Spodoptera\ albula}$",
    "Gastropoda": "Gastropoda",
    "Nezara viridula (adult)": r"$\it{Nezara\ viridula}$ (adult)",
    "Coccinellidae": "Coccinellidae",
    "Anticarsia gemmatalis": r"$\it{Anticarsia\ gemmatalis}$",
    "Edessa meditabunda": r"$\it{Edessa\ meditabunda}$",
    "Lagria villosa": r"$\it{Lagria\ villosa}$",
    "Rhammatocerus schistocercoides": r"$\it{Rhammatocerus\ schistocercoides}$",
    "Nezara viridula (nymph)": r"$\it{Nezara\ viridula}$ (nymph)",
}
# taxonomic granularity, taxon and agronomic role (literature-based characterization, not derived from the data)
_I12C_TAXONOMY = {
    "Euschistus heros (adult)": ("species, developmental stage", "Hemiptera: Pentatomidae", "pest (soybean, key)"),
    "Euschistus heros (nymph)": ("species, developmental stage", "Hemiptera: Pentatomidae", "pest (soybean, key)"),
    "Diabrotica speciosa": ("species", "Coleoptera: Chrysomelidae", "pest (soybean, maize, bean)"),
    "Spodoptera albula": ("species", "Lepidoptera: Noctuidae", "secondary pest (soybean defoliator)"),
    "Gastropoda": ("class (slugs/snails)", "Mollusca: Gastropoda", "non-insect; occasional pest (no-till seedlings)"),
    "Nezara viridula (adult)": ("species, developmental stage", "Hemiptera: Pentatomidae", "pest (soybean)"),
    "Coccinellidae": ("family", "Coleoptera: Coccinellidae", "natural enemy (predominantly predatory; not a pest)"),
    "Anticarsia gemmatalis": ("species", "Lepidoptera: Erebidae", "pest (soybean defoliator, key)"),
    "Edessa meditabunda": ("species", "Hemiptera: Pentatomidae", "secondary pest (soybean)"),
    "Lagria villosa": ("species", "Coleoptera: Tenebrionidae (Lagriinae)", "minor/occasional; low economic importance"),
    "Rhammatocerus schistocercoides": ("species", "Orthoptera: Acrididae", "occasional pest (outbreaks in crops/pastures)"),
    "Nezara viridula (nymph)": ("species, developmental stage", "Hemiptera: Pentatomidae", "pest (soybean)"),
}

# ------------------------------------------------------------------------------------------------------- Cotton
# Internal category names stay "class_<n>" (they are written into the frozen dataset_coco.json). Readable names come
# from the scientific_name list in clip_labels.py of the first author's repository
# (github.com/saandoo9/TFG_Clasificacion_de_plagas), taken in index order (list position n = class_<n>). The order was
# checked against all 414 images: every class is visually consistent with its name except class_2, whose images
# depict shield bugs (Pentatomidae); the original label "Miridae" is kept. "(adult)" is added where the same species
# also has a larva class.
COTTON_N = 19
_COT_CLASSES = [f"class_{i}" for i in range(COTTON_N)]
_COT_INFO = [  # (name, short, display, granularity, taxon, agronomic role)
    ("Agriotes spp.", "Agriotes spp.", r"$\it{Agriotes}$ spp.", "genus", "Coleoptera: Elateridae", "pest (wireworms)"),
    ("Anthonomus grandis (adult)", "A. grandis (A)", r"$\it{Anthonomus\ grandis}$ (adult)", "species, developmental stage", "Coleoptera: Curculionidae", "pest (cotton boll weevil, key)"),
    ("Miridae", "Miridae", "Miridae", "family", "Hemiptera: Miridae", "pest (plant bugs)"),
    ("Pectinophora gossypiella (adult)", "P. gossypiella (A)", r"$\it{Pectinophora\ gossypiella}$ (adult)", "species, developmental stage", "Lepidoptera: Gelechiidae", "pest (pink bollworm, key)"),
    ("Spodoptera littoralis (adult)", "S. littoralis (A)", r"$\it{Spodoptera\ littoralis}$ (adult)", "species, developmental stage", "Lepidoptera: Noctuidae", "pest (cotton leafworm)"),
    ("Tetranychus urticae", "T. urticae", r"$\it{Tetranychus\ urticae}$", "species", "Acari: Tetranychidae", "pest (spider mite; not an insect)"),
    ("Thrips tabaci", "T. tabaci", r"$\it{Thrips\ tabaci}$", "species", "Thysanoptera: Thripidae", "pest"),
    ("Aphididae", "Aphididae", "Aphididae", "family", "Hemiptera: Aphididae", "pest (aphids)"),
    ("Bemisia tabaci", "B. tabaci", r"$\it{Bemisia\ tabaci}$", "species", "Hemiptera: Aleyrodidae", "pest (whitefly)"),
    ("Earias insulana (adult)", "E. insulana (A)", r"$\it{Earias\ insulana}$ (adult)", "species, developmental stage", "Lepidoptera: Nolidae", "pest (spiny bollworm)"),
    ("Helicoverpa armigera (adult)", "H. armigera (A)", r"$\it{Helicoverpa\ armigera}$ (adult)", "species, developmental stage", "Lepidoptera: Noctuidae", "pest (cotton bollworm, key)"),
    ("Chrysopidae", "Chrysopidae", "Chrysopidae", "family", "Neuroptera: Chrysopidae", "natural enemy (lacewings)"),
    ("Coccinellidae", "Coccinellidae", "Coccinellidae", "family", "Coleoptera: Coccinellidae", "natural enemy (lady beetles)"),
    ("Nabidae", "Nabidae", "Nabidae", "family", "Hemiptera: Nabidae", "natural enemy (damsel bugs)"),
    ("Anthonomus grandis (larva)", "A. grandis (L)", r"$\it{Anthonomus\ grandis}$ (larva)", "species, developmental stage", "Coleoptera: Curculionidae", "pest (cotton boll weevil, key)"),
    ("Pectinophora gossypiella (larva)", "P. gossypiella (L)", r"$\it{Pectinophora\ gossypiella}$ (larva)", "species, developmental stage", "Lepidoptera: Gelechiidae", "pest (pink bollworm, key)"),
    ("Spodoptera littoralis (larva)", "S. littoralis (L)", r"$\it{Spodoptera\ littoralis}$ (larva)", "species, developmental stage", "Lepidoptera: Noctuidae", "pest (cotton leafworm)"),
    ("Earias insulana (larva)", "E. insulana (L)", r"$\it{Earias\ insulana}$ (larva)", "species, developmental stage", "Lepidoptera: Nolidae", "pest (spiny bollworm)"),
    ("Helicoverpa armigera (larva)", "H. armigera (L)", r"$\it{Helicoverpa\ armigera}$ (larva)", "species, developmental stage", "Lepidoptera: Noctuidae", "pest (cotton bollworm, key)"),
]
assert len(_COT_INFO) == COTTON_N

_WHEAT = ["Coccinellidae"]
# per-dataset vocabulary: CLASSES, SHORT, DISPLAY, TAXONOMY, NAME (used directly by cross-dataset overviews)
VOCAB = {
    "insect12c": (_I12C_CLASSES, _I12C_SHORT, _I12C_DISPLAY, _I12C_TAXONOMY, {c: c for c in _I12C_CLASSES}),
    "wheat": (_WHEAT, {"Coccinellidae": "Coccinellidae"}, {"Coccinellidae": "Coccinellidae"},
              {"Coccinellidae": ("family", "Coleoptera: Coccinellidae", "natural enemy (lady beetles)")},
              {"Coccinellidae": "Coccinellidae"}),
    "cotton": (_COT_CLASSES, {c: i[1] for c, i in zip(_COT_CLASSES, _COT_INFO)},
               {c: i[2] for c, i in zip(_COT_CLASSES, _COT_INFO)}, {c: i[3:] for c, i in zip(_COT_CLASSES, _COT_INFO)},
               {c: i[0] for c, i in zip(_COT_CLASSES, _COT_INFO)}),
}
if DATASET not in VOCAB:  # pragma: no cover
    raise ValueError(DATASET)
CLASSES, SHORT, DISPLAY, TAXONOMY, NAME = VOCAB[DATASET]


def short_display(short: str, display: str) -> str:
    """Abbreviated name for small figures, italicised like the display name (genus/species italic, rank/stage roman).

    Words are separate \\mathit blocks joined by a thin space, which avoids mathtext's extra gap after "E."."""
    if "$" not in display:
        return short
    main, suffix = (short.split(" (", 1)[0], " (" + short.split(" (", 1)[1]) if " (" in short else (short, "")
    if main.endswith(" spp."):
        return r"$\mathit{" + main[:-5] + "}$ spp." + suffix
    return "$" + r"\ ".join(r"\mathit{" + w + "}" for w in main.split()).replace(r".}\ ", r".}\," ) + "$" + suffix


CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)


def category_id(original: str) -> int:
    """Category id of an original class label (INSECT12C: VOC <name>; cotton: number string from data_config.yaml)."""
    if DATASET == "insect12c":
        return CLASS_TO_ID[INSECT12C_NAME_TO_CLASS[str(original)]]
    if DATASET == "wheat":
        assert str(original) == "0", original
        return 0
    return CLASS_TO_ID[f"class_{int(original)}"]


def mapping_table() -> list[dict]:
    if DATASET == "insect12c":
        rows = [{"original_class": k, "category_id": CLASS_TO_ID[v], "category": v} for k, v in INSECT12C_NAME_TO_CLASS.items()]
    elif DATASET == "wheat":
        rows = [{"original_class": "0", "category_id": 0, "category": "Coccinellidae"}]
    else:
        rows = [{"original_class": str(i), "category_id": i, "category": c} for i, c in enumerate(CLASSES)]
    for r in rows:
        r["name"] = NAME[r["category"]]
        g, t, role = TAXONOMY[r["category"]]
        r.update(granularity=g, taxon=t, agronomic_role=role)
    return sorted(rows, key=lambda r: r["category_id"])
