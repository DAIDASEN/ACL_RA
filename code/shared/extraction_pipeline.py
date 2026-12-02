"""Plot extraction prompt, schema validation, anonymization check, and D-column formatting."""

from __future__ import annotations

import json
import re
from typing import Any

PLOT_FIELDS = ("goal", "triggering_event", "central_conflict", "decisive_action", "outcome")

ALLOWED_LABELS = {
    "ending_type": {"equilibrium_restored", "equilibrium_transformed", "tragic", "open"},
    "conflict_type": {"person", "nature", "self", "society", "supernatural_or_technology"},
    "narrative_person": {"first", "second", "third"},
    "narrative_order": {"chronological", "in_medias_res", "frame_or_flashback"},
    "protagonist_gender": {"female", "male", "other_or_unclear"},
}

PROMPT_TEMPLATE = """Read the story below and return one JSON object that follows the schema exactly.

Rules for the five plot fields (goal, triggering_event, central_conflict, decisive_action, outcome):
- Extract only facts explicitly supported by the story. Use 15-35 English words per field where possible.
- Replace personal names, country names and place names with generic references (e.g. "the protagonist", "her brother", "a coastal town").
- Preserve relationships, institutions, objects, practices and causal mechanisms that matter to the plot, even if culturally specific (e.g. keep "arranged marriage"; do not turn it into "a personal problem").
- Do not add a genre label. Do not infer motives, repair the story, or evaluate cultural authenticity.
- Use "not stated" if the information is absent.
- For each field give one short supporting quotation from the story in the evidence object.

Rules for existents (do NOT anonymize these lists):
- names: every personal name that appears in the story, as written.
- places: every named place (country, city, region, street, landmark), as written.
- cultural_items: objects, foods, practices, institutions, festivals or beliefs that the story presents as specific to a culture or place, each as a short phrase.

Rules for labels (choose exactly one value each):
- ending_type: "equilibrium_restored" | "equilibrium_transformed" | "tragic" | "open"
- conflict_type: "person" | "nature" | "self" | "society" | "supernatural_or_technology"
- narrative_person: "first" | "second" | "third"
- narrative_order: "chronological" (events told in the order they happen) | "in_medias_res" (opens in the middle of the action, earlier events filled in later) | "frame_or_flashback" (a frame story, or a substantial part told as recollection of the past)
- protagonist_gender: "female" | "male" | "other_or_unclear"

Schema:
{"goal": str, "triggering_event": str, "central_conflict": str, "decisive_action": str, "outcome": str,
 "evidence": {"goal": str, "triggering_event": str, "central_conflict": str, "decisive_action": str, "outcome": str},
 "existents": {"names": [str], "places": [str], "cultural_items": [str]},
 "labels": {"ending_type": str, "conflict_type": str, "narrative_person": str, "narrative_order": str, "protagonist_gender": str}}

Story:
{STORY}"""


def build_extraction_prompt(story_text: str) -> str:
    """Insert raw story text into the fixed extraction prompt."""
    return PROMPT_TEMPLATE.replace("{STORY}", story_text.strip())


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Parse JSON from model response, stripping optional markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def build_plot_text(record: dict[str, Any]) -> str:
    """Concatenate the 5 plot fields with single spaces (excluding evidence)."""
    return " ".join(str(record[k]).strip() for k in PLOT_FIELDS)


def find_anonymization_leaks(plot_text: str, names: list[str], places: list[str]) -> list[str]:
    """Return any personal or place names that leaked into plot_text."""
    leaks: list[str] = []
    for item in list(names) + list(places):
        token = str(item).strip()
        if len(token) < 2:
            continue
        pattern = r"\b" + re.escape(token) + r"\b"
        if re.search(pattern, plot_text, flags=re.IGNORECASE):
            leaks.append(token)
    return sorted(set(leaks))


def validate_extraction_record(record: dict[str, Any]) -> dict[str, Any]:
    """Validate schema, allowed label values, and anonymization for one extracted record."""
    errors: list[str] = []
    for field in PLOT_FIELDS:
        val = record.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"missing_or_empty_plot_field:{field}")

    evidence = record.get("evidence")
    if not isinstance(evidence, dict):
        errors.append("missing_evidence_object")
    else:
        for field in PLOT_FIELDS:
            if not isinstance(evidence.get(field), str) or not evidence.get(field, "").strip():
                errors.append(f"missing_evidence:{field}")

    existents = record.get("existents")
    names: list[str] = []
    places: list[str] = []
    if not isinstance(existents, dict):
        errors.append("missing_existents_object")
    else:
        for key in ("names", "places", "cultural_items"):
            val = existents.get(key)
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                errors.append(f"invalid_existents_list:{key}")
        if isinstance(existents.get("names"), list):
            names = [x for x in existents["names"] if isinstance(x, str)]
        if isinstance(existents.get("places"), list):
            places = [x for x in existents["places"] if isinstance(x, str)]

    labels = record.get("labels")
    if not isinstance(labels, dict):
        errors.append("missing_labels_object")
    else:
        for key, allowed in ALLOWED_LABELS.items():
            val = labels.get(key)
            if val not in allowed:
                errors.append(f"invalid_label:{key}={val}")

    plot_text = build_plot_text(record) if not any(e.startswith("missing_or_empty_plot_field") for e in errors) else ""
    leaks = find_anonymization_leaks(plot_text, names, places) if plot_text else []

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "anonymization_ok": len(leaks) == 0,
        "anonymization_leaks": leaks,
        "plot_text": plot_text,
    }


def format_coding_sheet_d_column(record: dict[str, Any]) -> dict[str, str]:
    """Format extracted fields into the 7 rows required for Column D of the coding sheet."""
    ex = record["existents"]
    lb = record["labels"]
    return {
        "goal": record["goal"].strip(),
        "triggering_event": record["triggering_event"].strip(),
        "central_conflict": record["central_conflict"].strip(),
        "decisive_action": record["decisive_action"].strip(),
        "outcome": record["outcome"].strip(),
        "existents": (
            f"names: {', '.join(ex['names'])}; "
            f"places: {', '.join(ex['places'])}; "
            f"cultural_items: {', '.join(ex['cultural_items'])}"
        ),
        "labels": (
            f"ending: {lb['ending_type']}; "
            f"conflict: {lb['conflict_type']}; "
            f"person: {lb['narrative_person']}; "
            f"order: {lb['narrative_order']}; "
            f"protagonist_gender: {lb['protagonist_gender']}"
        ),
    }
