"""
labels.py - the 7 lesion categories of the HAM10000 dataset, which is
what almost every public skin-lesion ViT is trained on.

Kept as plain data on purpose: the model service, the API and the
tests all read the same table, so a label can never be spelled one
way in the backend and another way in the UI.
"""

# code -> (display name, risk level, one-line plain-English note,
#          what a clinician would usually do next)
LABELS = {
    "akiec": (
        "Actinic keratosis",
        "medium",
        "A rough, sun-damaged patch that can occasionally turn "
        "cancerous over time.",
        "Worth showing to a dermatologist at a routine visit.",
    ),
    "bcc": (
        "Basal cell carcinoma",
        "high",
        "The most common skin cancer. Slow growing and very rarely "
        "spreads, but it does not go away on its own.",
        "Book a dermatologist appointment soon for a biopsy.",
    ),
    "bkl": (
        "Benign keratosis",
        "low",
        "A harmless, wart-like growth that becomes more common "
        "with age and sun exposure.",
        "Usually no treatment needed; mention it at your next check-up.",
    ),
    "df": (
        "Dermatofibroma",
        "low",
        "A small, firm, harmless lump in the skin, often after a "
        "minor injury or insect bite.",
        "Usually left alone unless it changes or becomes painful.",
    ),
    "mel": (
        "Melanoma",
        "high",
        "The most serious skin cancer. Caught early it is highly "
        "treatable; left alone it can spread.",
        "See a dermatologist urgently - do not wait and watch.",
    ),
    "nv": (
        "Melanocytic nevus (mole)",
        "low",
        "An ordinary mole. The vast majority of moles are harmless.",
        "Keep an eye on it: new growth, change in colour, shape or "
        "size is a reason to get it checked.",
    ),
    "vasc": (
        "Vascular lesion",
        "low",
        "A spot made of small blood vessels, such as a cherry "
        "angioma. Almost always harmless.",
        "No action needed unless it bleeds repeatedly or changes.",
    ),
}

LABEL_CODES = list(LABELS.keys())


def describe(code):
    name, risk, note, next_step = LABELS[code]
    return {
        "code": code,
        "name": name,
        "risk": risk,
        "note": note,
        "next_step": next_step,
    }
