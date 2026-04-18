import json
from pathlib import Path


DEFAULT_CONCEPTS = {
    "Arborio": ["short plump", "oval shaped", "chalky white center"],
    "Basmati": ["extra long slender", "sharp pointed ends", "needle-like shape"],
    "Ipsala": ["large thick", "broad and bulky", "heavy round"],
    "Jasmine": ["long translucent", "glossy smooth", "softly rounded ends"],
    "Karacadag": ["perfectly round", "very short stubby", "dark amber tint"],
}


def load_concepts(concepts_path):
    concepts_path = Path(concepts_path)
    if not concepts_path.exists():
        raise FileNotFoundError(f"Concept file not found: {concepts_path}")
    with concepts_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    _validate_concepts(data)
    return data


def save_concepts(concepts, concepts_path):
    concepts_path = Path(concepts_path)
    concepts_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_concepts(concepts)
    with concepts_path.open("w", encoding="utf-8") as file:
        json.dump(concepts, file, ensure_ascii=True, indent=2)


def _validate_concepts(concepts):
    if not isinstance(concepts, dict) or not concepts:
        raise ValueError("Concepts must be a non-empty JSON object.")
    for label, items in concepts.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Each concept key must be a non-empty string label.")
        if not isinstance(items, list) or len(items) == 0:
            raise ValueError(f"Label '{label}' must map to a non-empty list of concepts.")
        for concept in items:
            if not isinstance(concept, str) or not concept.strip():
                raise ValueError(f"Label '{label}' contains an invalid concept string.")
