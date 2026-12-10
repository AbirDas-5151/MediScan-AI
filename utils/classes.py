"""Class definitions for the HAM10000 skin-lesion classifier.

CLASS_CODES is the order of the model's 7 outputs. It must match the order
used when the weights were trained. The released weights were trained with
labels numbered in order of first appearance in HAM10000_metadata.csv,
which is the order below. Training now uses this fixed list too
(see utils/dataset_loader.py), so the mapping can no longer drift.
"""

CLASS_CODES = ["bkl", "nv", "df", "mel", "vasc", "bcc", "akiec"]

CLASS_LABELS = {
    "akiec": "Actinic keratoses (akiec)",
    "bcc": "Basal cell carcinoma (bcc)",
    "bkl": "Benign keratosis-like lesions (bkl)",
    "df": "Dermatofibroma (df)",
    "mel": "Melanoma (mel)",
    "nv": "Melanocytic nevi (nv)",
    "vasc": "Vascular lesions (vasc)",
}

CLASS_NAMES = [CLASS_LABELS[c] for c in CLASS_CODES]
NUM_CLASSES = len(CLASS_CODES)
