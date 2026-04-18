import json

import requests

from rice_classification.core.concepts import save_concepts


def generate_concepts_with_gemini(labels, api_key, model_name="gemini-1.5-flash"):
    cleaned_labels = [label.strip() for label in labels if label.strip()]
    if not cleaned_labels:
        raise ValueError("Please provide at least one label.")
    if not api_key.strip():
        raise ValueError("Gemini API key is required.")

    prompt = (
        "You are an expert in rice grain visual taxonomy.\n"
        "Given these labels, generate exactly 3 short visual concepts for each label.\n"
        "Rules:\n"
        "- output ONLY valid JSON object\n"
        "- keys are labels exactly as provided\n"
        "- each value is array of 3 short strings\n"
        "- no markdown, no explanations\n\n"
        f"labels: {cleaned_labels}"
    )

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(url, json=payload, timeout=45)
    response.raise_for_status()
    body = response.json()

    text = body["candidates"][0]["content"]["parts"][0]["text"]
    concepts = _extract_json(text)
    _validate_labels(concepts, cleaned_labels)
    return concepts


def generate_and_save_concepts(labels, api_key, output_path, model_name="gemini-1.5-flash"):
    concepts = generate_concepts_with_gemini(labels, api_key, model_name=model_name)
    save_concepts(concepts, output_path)
    return concepts


def _extract_json(text):
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(raw)


def _validate_labels(concepts, labels):
    missing = [label for label in labels if label not in concepts]
    if missing:
        raise ValueError(f"Gemini output is missing labels: {missing}")
