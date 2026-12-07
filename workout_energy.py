"""Calories burned in a workout: MET × body weight (kg) × hours.

MET values come from the Compendium of Physical Activities (Ainsworth et al., 2011; Herrmann et al.,
2024), one value per intensity (light, moderate, vigorous). A workout type the table does not know is
handed to the AI coach, which only picks a MET value; the arithmetic always stays here. Without a
provider the estimate falls back to a general activity of that intensity.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from llm_providers import Provider, ProviderError

logger = logging.getLogger(__name__)

INTENSITIES = ("light", "moderate", "vigorous")
DEFAULT_WEIGHT_KG = 70.0
MET_MIN, MET_MAX = 1.5, 16.0
GENERAL_MET = {"light": 3.5, "moderate": 5.0, "vigorous": 7.0}

# key: (light, moderate, vigorous MET, keywords in English and Ukrainian, matched as word prefixes)
ACTIVITIES: dict[str, tuple[tuple[float, float, float], tuple[str, ...]]] = {
    "running": ((7.0, 9.8, 11.5), ("run", "jog", "sprint", "біг", "бігов", "пробіж", "спринт")),
    "walking": ((2.8, 3.5, 5.0), ("walk", "ходьб", "прогулян", "кроки")),
    "hiking": ((5.3, 6.0, 7.8), ("hik", "trek", "похід", "трекінг", "хайкінг")),
    "cycling": ((4.0, 6.8, 10.0), ("cycl", "bike", "biking", "spin", "вело", "сайкл", "спінінг")),
    "swimming": ((5.8, 7.0, 9.8), ("swim", "плаван", "басейн")),
    "strength training": ((3.5, 5.0, 6.0), ("strength", "weight", "gym", "lift", "силов", "зал", "штанг",
                                            "гантел", "тренажер")),
    "HIIT / circuit training": ((6.0, 8.0, 10.0), ("hiit", "circuit", "crossfit", "tabata", "інтервал",
                                                    "кросфіт", "табата", "кругов")),
    "yoga": ((2.5, 3.0, 4.0), ("yoga", "йог")),
    "pilates": ((2.8, 3.0, 3.8), ("pilates", "пілатес")),
    "stretching": ((2.3, 2.5, 3.0), ("stretch", "розтяж", "стретч", "мобільн")),
    "rowing": ((4.8, 7.0, 8.5), ("row", "весл", "гребл")),
    "elliptical": ((4.6, 5.0, 6.5), ("ellipt", "орбітрек", "еліпс")),
    "dancing": ((3.5, 5.0, 7.3), ("danc", "zumba", "танц", "зумба")),
    "football": ((5.0, 7.0, 10.0), ("football", "soccer", "футбол")),
    "basketball": ((4.5, 6.5, 8.0), ("basketball", "баскетбол")),
    "volleyball": ((3.0, 4.0, 6.0), ("volleyball", "волейбол")),
    "tennis": ((5.0, 7.3, 8.0), ("tennis", "теніс", "padel", "падел")),
    "boxing / martial arts": ((5.5, 7.8, 10.3), ("box", "kickbox", "martial", "mma", "karate", "judo",
                                                  "бокс", "кікбокс", "єдиноборств", "карате", "дзюдо")),
    "jump rope": ((8.8, 11.0, 12.3), ("jump rope", "skipping", "скакал")),
    "skiing": ((5.3, 7.0, 9.0), ("ski", "лиж", "сноуборд", "snowboard")),
    "skating": ((5.0, 7.0, 9.0), ("skat", "ковзан", "ролик")),
    "climbing": ((5.8, 7.5, 8.0), ("climb", "boulder", "скелелаз", "болдер")),
}


@dataclass
class Estimate:
    kcal: int
    met: float
    weight_kg: float
    minutes: int
    intensity: str
    activity: str      # what the MET value describes (AI names follow the user's language)
    source: str        # "table", "ai" or "general"


def match_activity(workout_type: str) -> str | None:
    """The table activity whose keyword starts a word of the workout type, if any."""
    text = (workout_type or "").lower()
    words = re.findall(r"[\w'’-]+", text)
    for name, (_, keywords) in ACTIVITIES.items():
        for kw in keywords:
            if " " in kw:
                if kw in text:
                    return name
            elif any(w.startswith(kw) for w in words):
                return name
    return None


def kcal_for(met: float, weight_kg: float, minutes: int) -> int:
    return round(met * weight_kg * minutes / 60)


MET_TOOL = {
    "name": "submit_met",
    "description": "Report the MET value of the workout at the given intensity.",
    "input_schema": {
        "type": "object",
        "properties": {
            "met": {"type": "number", "description": "MET value, 1.5 to 16, as in the Compendium of Physical Activities."},
            "activity": {"type": "string", "description": "Short name of the activity the value describes, in the requested language."},
        },
        "required": ["met", "activity"],
        "additionalProperties": False,
    },
}

MET_PROMPT = ("You estimate energy expenditure for a fitness app. Given a workout as the user typed it "
              "(any language) and its intensity, call submit_met with the MET value from the Compendium of "
              "Physical Activities that best matches it. Do not compute calories. Stay realistic: most "
              "workouts are 3 to 12 MET.")


def ask_ai_for_met(provider: Provider, workout_type: str, intensity: str,
                   language: str = "English") -> tuple[float, str] | None:
    """One short call: the model returns a MET value through a tool; None when it cannot."""
    try:
        convo = provider.start(MET_PROMPT, f"Workout: {workout_type}\nIntensity: {intensity}\n"
                                           f"Name the activity in {language}.", [MET_TOOL])
        reply = convo.send()
    except ProviderError as exc:
        logger.warning("MET lookup failed: %s", exc)
        return None
    call = next((c for c in reply.tool_calls if c.name == MET_TOOL["name"]), None)
    if call is not None:
        met, activity = call.args.get("met"), str(call.args.get("activity") or workout_type)
    else:  # a model that answers in text: take the first number
        found = re.search(r"\d+(?:[.,]\d+)?", reply.text or "")
        met, activity = (found.group().replace(",", ".") if found else None), workout_type
    try:
        met = float(met)
    except (TypeError, ValueError):
        return None
    return min(max(met, MET_MIN), MET_MAX), activity[:60]


def estimate_workout(workout_type: str, minutes: int, intensity: str, weight_kg: float | None,
                     provider: Provider | None = None, language: str = "English") -> Estimate:
    intensity = intensity if intensity in INTENSITIES else "moderate"
    weight = float(weight_kg) if weight_kg else DEFAULT_WEIGHT_KG
    level = INTENSITIES.index(intensity)

    name = match_activity(workout_type)
    if name:
        met, source = ACTIVITIES[name][0][level], "table"
    else:
        found = (ask_ai_for_met(provider, workout_type, intensity, language)
                 if provider and workout_type.strip() else None)
        if found:
            (met, name), source = found, "ai"
        else:
            met, name, source = GENERAL_MET[intensity], "general activity", "general"
    return Estimate(kcal=kcal_for(met, weight, minutes), met=met, weight_kg=round(weight, 1), minutes=minutes,
                    intensity=intensity, activity=name, source=source)
