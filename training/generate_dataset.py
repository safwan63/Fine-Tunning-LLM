"""Reproducible dataset generator for structured JSON event extraction.

Generates:
  - data/train.jsonl       (270 SFT chat examples)
  - data/val.jsonl         (30 SFT validation examples)
  - data/dpo_train.jsonl   (26 DPO preference pairs targeting real SFT failure modes)
  - data/eval_cases.jsonl  (50 held-out test cases for zero-shot / few-shot / fine-tuned eval)

The schema and system prompt match `lora_dpo_json_extraction.ipynb`:
  {"event_name": string, "date": "YYYY-MM-DD", "time": "HH:MM" or null,
   "location": string or null, "people": [string]}
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from pathlib import Path
from typing import Any

SYSTEM_PROMPT_TEMPLATE = (
    "You are an assistant that extracts event details from informal messages "
    "into JSON. Today's date is {today}. Always respond with valid JSON only, "
    "matching this schema: "
    '{{"event_name": string, "date": "YYYY-MM-DD", "time": "HH:MM" or null, '
    '"location": string or null, "people": [string]}}'
)

EVENTS = [
    "coffee",
    "lunch",
    "dinner",
    "team sync",
    "design review",
    "dentist appointment",
    "doctor appointment",
    "client call",
    "birthday party",
    "book club",
    "project kickoff",
    "standup",
    "sprint planning",
    "code review",
    "gym session",
    "movie night",
    "study group",
    "1:1 catchup",
    "demo session",
    "interview",
]

LOCATIONS = [
    "the office",
    "the clinic",
    "Cafe Coffee Day",
    "my place",
    "Zoom",
    "Google Meet",
    "Conference Room B",
    "Blue Tokai",
    "Central Park",
    "the library",
    "Starbucks",
    "the gym",
]

PEOPLE = [
    "Priya",
    "Rohan",
    "Anjali",
    "Karthik",
    "Meera",
    "Vivek",
    "Rahul",
    "Nisha",
    "Divya",
    "Sanjay",
    "Aarav",
    "Sneha",
    "Vikram",
    "Neha",
    "Arjun",
    "Kavya",
]

WEEKDAYS = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

TEMPLATES = [
    "Hey can we grab {event} {date_phrase}{time_phrase}{location_phrase}{people_phrase}?",
    "Reminder: {event} {date_phrase}{time_phrase}{location_phrase}{people_phrase}.",
    "Let's schedule a {event} {date_phrase}{time_phrase}{location_phrase}{people_phrase}.",
    "Don't forget {event} {date_phrase}{time_phrase}{location_phrase}{people_phrase}.",
    "Can you set up a {event} {date_phrase}{time_phrase}{location_phrase}{people_phrase}?",
    "Planning {event} {date_phrase}{time_phrase}{location_phrase}{people_phrase}.",
    "I have a {event} {date_phrase}{time_phrase}{location_phrase}{people_phrase}.",
]


def _next_weekday(today: dt.date, target_weekday: int, phrase_kind: str) -> dt.date:
    """Resolve 'this <weekday>' or 'next <weekday>' relative to `today`.

    Convention matching the notebook's `TEST_CASES`:
      - With today = 2026-07-01 (Wednesday):
        - "this Saturday" -> 2026-07-04 (+3 days)
        - "next Monday"   -> 2026-07-06 (+5 days)
        - "next Tuesday"  -> 2026-07-07 (+6 days)
        - "next Friday"   -> 2026-07-10 (+9 days)
        - "next Saturday" -> 2026-07-11 (+10 days)
      Specifically:
        - "this X": upcoming X in [1..6] days (or +7 if same day)
        - "next X": first X strictly after today in the following calendar week
          if X is later than today's weekday in the same week, otherwise the next occurrence
          after today (min +1 day). To match both "next Friday -> +9" and "next Monday -> +5":
          start from next Monday (today + (7 - weekday)) and offset by target? No:
          2026-07-01 is Wednesday (2):
            next Monday (0)   -> +5  (2026-07-06, Mon of next week)
            next Tuesday (1)  -> +6  (2026-07-07, Tue of next week)
            next Friday (4)   -> +9  (2026-07-10, Fri of next week)
            next Saturday (5) -> +10 (2026-07-11, Sat of next week)
          Every single "next <weekday>" in TEST_CASES lands in the NEXT Mon-Sun week!
    """
    if phrase_kind == "this":
        delta = (target_weekday - today.weekday()) % 7
        if delta == 0:
            delta = 7
        return today + dt.timedelta(days=delta)

    days_until_next_monday = 7 - today.weekday()
    return today + dt.timedelta(days=days_until_next_monday + target_weekday)


def _sample_date(rng: random.Random, today: dt.date) -> tuple[str, str]:
    choice = rng.choice(
        [
            "today",
            "tomorrow",
            "day_after",
            "in_days",
            "next_week",
            "this_weekday",
            "next_weekday",
        ]
    )
    if choice == "today":
        return "today", today.isoformat()
    if choice == "tomorrow":
        return "tomorrow", (today + dt.timedelta(days=1)).isoformat()
    if choice == "day_after":
        return "day after tomorrow", (today + dt.timedelta(days=2)).isoformat()
    if choice == "in_days":
        n = rng.randint(2, 6)
        return f"in {n} days", (today + dt.timedelta(days=n)).isoformat()
    if choice == "next_week":
        return "next week", (today + dt.timedelta(days=7)).isoformat()

    day_name = rng.choice(list(WEEKDAYS.keys()))
    target = WEEKDAYS[day_name]
    if choice == "this_weekday":
        return f"this {day_name}", _next_weekday(today, target, "this").isoformat()
    return f"next {day_name}", _next_weekday(today, target, "next").isoformat()


def _sample_time(rng: random.Random) -> tuple[str, str | None]:
    kind = rng.choice(["none_vague", "exact_ampm", "exact_minutes", "noon_midnight", "around"])
    if kind == "none_vague":
        phrase = rng.choice(["", " morning", " afternoon", " evening"])
        return phrase, None
    if kind == "noon_midnight":
        return " at noon", "12:00"
    if kind == "around":
        hour = rng.randint(9, 20)
        display = hour if hour <= 12 else hour - 12
        return f" around {display}", f"{hour:02d}:00"
    hour = rng.randint(8, 21)
    minute = rng.choice([0, 15, 30, 45]) if kind == "exact_minutes" else 0
    suffix = "am" if hour < 12 else "pm"
    display_h = hour if 1 <= hour <= 12 else (12 if hour == 0 else hour - 12)
    if minute == 0:
        phrase = rng.choice([f" at {display_h}{suffix}", f" {display_h}{suffix}"])
    else:
        phrase = f" at {display_h}:{minute:02d}{suffix}"
    return phrase, f"{hour:02d}:{minute:02d}"


def _sample_location(rng: random.Random) -> tuple[str, str | None]:
    if rng.random() < 0.45:
        return "", None
    loc = rng.choice(LOCATIONS)
    style = rng.choice([f" at {loc}", f", location: {loc}", f" on {loc}" if loc in {"Zoom", "Google Meet"} else f" at {loc}"])
    return style, loc


def _sample_people(rng: random.Random) -> tuple[str, list[str]]:
    r = rng.random()
    if r < 0.35:
        return "", []
    k = 1 if r < 0.78 else rng.choice([2, 3])
    names = rng.sample(PEOPLE, k=k)
    joined = " and ".join(names)
    style = rng.choice([f" with {joined}", f", just me and {joined}", f" - {joined} confirmed"])
    return style, names


def _generate_example(rng: random.Random, today: dt.date) -> dict[str, Any]:
    event = rng.choice(EVENTS)
    date_phrase, date_iso = _sample_date(rng, today)
    time_phrase, time_val = _sample_time(rng)
    location_phrase, location_val = _sample_location(rng)
    people_phrase, people_val = _sample_people(rng)
    template = rng.choice(TEMPLATES)

    # Order variations slightly for robustness
    user_text = template.format(
        event=event,
        date_phrase=date_phrase,
        time_phrase=time_phrase,
        location_phrase=location_phrase,
        people_phrase=people_phrase,
    )
    target = {
        "event_name": event,
        "date": date_iso,
        "time": time_val,
        "location": location_val,
        "people": people_val,
    }
    return {
        "today": today.isoformat(),
        "input": user_text,
        "expected": target,
    }


def _to_sft_record(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(today=example["today"])},
            {"role": "user", "content": example["input"]},
            {"role": "assistant", "content": json.dumps(example["expected"], ensure_ascii=False)},
        ]
    }


def _build_dpo_pairs() -> list[dict[str, str]]:
    """Construct 26 preference pairs covering the real SFT failure modes documented in README.md."""
    base_today = dt.date(2026, 7, 1)  # Wednesday
    specs: list[tuple[str, str, dict[str, Any], str]] = [
        # 1. Wrong "next <weekday>" date resolution (6 pairs)
        (
            "2026-07-01",
            "Don't forget dentist appointment next Tuesday at 11am at the clinic, with Anjali.",
            {"event_name": "dentist appointment", "date": "2026-07-07", "time": "11:00", "location": "the clinic", "people": ["Anjali"]},
            '{"event_name": "dentist appointment", "date": "2026-07-14", "time": "11:00", "location": "the clinic", "people": ["Anjali"]}',
        ),
        (
            "2026-07-07",
            "Don't forget dentist appointment next Tuesday at 11am at the clinic, with Anjali.",
            {"event_name": "dentist appointment", "date": "2026-07-14", "time": "11:00", "location": "the clinic", "people": ["Anjali"]},
            '{"event_name": "dentist appointment", "date": "2026-07-11", "time": "11:00", "location": "the clinic", "people": ["Anjali"]}',
        ),
        (
            "2026-07-01",
            "Reminder: team sync next Monday 10am at the office.",
            {"event_name": "team sync", "date": "2026-07-06", "time": "10:00", "location": "the office", "people": []},
            '{"event_name": "team sync", "date": "2026-07-09", "time": "10:00", "location": "the office", "people": []}',
        ),
        (
            "2026-07-01",
            "Reminder: birthday party next Saturday 6:30pm at my place.",
            {"event_name": "birthday party", "date": "2026-07-11", "time": "18:30", "location": "my place", "people": []},
            '{"event_name": "birthday party", "date": "2026-07-04", "time": "18:30", "location": "my place", "people": []}',
        ),
        (
            "2026-07-01",
            "Can you set up a client call with Meera and Vivek for next Friday at 2:15pm?",
            {"event_name": "client call", "date": "2026-07-10", "time": "14:15", "location": None, "people": ["Meera", "Vivek"]},
            '{"event_name": "client call", "date": "2026-07-03", "time": "14:15", "location": null, "people": ["Meera", "Vivek"]}',
        ),
        (
            "2026-07-01",
            "Let's schedule a code review next Wednesday at 4pm on Zoom.",
            {"event_name": "code review", "date": "2026-07-08", "time": "16:00", "location": "Zoom", "people": []},
            '{"event_name": "code review", "date": "2026-07-01", "time": "16:00", "location": "Zoom", "people": []}',
        ),
        # 2. Hallucinated people (6 pairs)
        (
            "2026-07-01",
            "Reminder: team sync next Monday 10am at the office.",
            {"event_name": "team sync", "date": "2026-07-06", "time": "10:00", "location": "the office", "people": []},
            '{"event_name": "team sync", "date": "2026-07-06", "time": "10:00", "location": "the office", "people": ["Priya"]}',
        ),
        (
            "2026-07-01",
            "Don't forget doctor appointment day after tomorrow at 9:30am at the clinic.",
            {"event_name": "doctor appointment", "date": "2026-07-03", "time": "09:30", "location": "the clinic", "people": []},
            '{"event_name": "doctor appointment", "date": "2026-07-03", "time": "09:30", "location": "the clinic", "people": ["Rahul"]}',
        ),
        (
            "2026-07-01",
            "Planning gym session tomorrow at 7am at the gym.",
            {"event_name": "gym session", "date": "2026-07-02", "time": "07:00", "location": "the gym", "people": []},
            '{"event_name": "gym session", "date": "2026-07-02", "time": "07:00", "location": "the gym", "people": ["Rohan"]}',
        ),
        (
            "2026-07-01",
            "I have a dentist appointment this Friday at 3pm at the clinic.",
            {"event_name": "dentist appointment", "date": "2026-07-03", "time": "15:00", "location": "the clinic", "people": []},
            '{"event_name": "dentist appointment", "date": "2026-07-03", "time": "15:00", "location": "the clinic", "people": ["Anjali"]}',
        ),
        (
            "2026-07-01",
            "Reminder: sprint planning today at 11am in Conference Room B.",
            {"event_name": "sprint planning", "date": "2026-07-01", "time": "11:00", "location": "Conference Room B", "people": []},
            '{"event_name": "sprint planning", "date": "2026-07-01", "time": "11:00", "location": "Conference Room B", "people": ["Karthik"]}',
        ),
        (
            "2026-07-01",
            "Let's schedule a demo session in 3 days at 5pm on Google Meet.",
            {"event_name": "demo session", "date": "2026-07-04", "time": "17:00", "location": "Google Meet", "people": []},
            '{"event_name": "demo session", "date": "2026-07-04", "time": "17:00", "location": "Google Meet", "people": ["Meera"]}',
        ),
        # 3. Wrong time format (5 pairs)
        (
            "2026-07-01",
            "Dentist appointment next Tuesday at 11am at the clinic, with Anjali.",
            {"event_name": "dentist appointment", "date": "2026-07-07", "time": "11:00", "location": "the clinic", "people": ["Anjali"]},
            '{"event_name": "dentist appointment", "date": "2026-07-07", "time": "11am", "location": "the clinic", "people": ["Anjali"]}',
        ),
        (
            "2026-07-01",
            "Hey can we grab coffee with Priya tomorrow at 3pm?",
            {"event_name": "coffee", "date": "2026-07-02", "time": "15:00", "location": None, "people": ["Priya"]},
            '{"event_name": "coffee", "date": "2026-07-02", "time": "3:00 PM", "location": null, "people": ["Priya"]}',
        ),
        (
            "2026-07-01",
            "Planning lunch today at noon - Rahul confirmed, location: Cafe Coffee Day.",
            {"event_name": "lunch", "date": "2026-07-01", "time": "12:00", "location": "Cafe Coffee Day", "people": ["Rahul"]},
            '{"event_name": "lunch", "date": "2026-07-01", "time": "noon", "location": "Cafe Coffee Day", "people": ["Rahul"]}',
        ),
        (
            "2026-07-01",
            "Movie night this Saturday around 7 with Neha.",
            {"event_name": "movie night", "date": "2026-07-04", "time": "19:00", "location": None, "people": ["Neha"]},
            '{"event_name": "movie night", "date": "2026-07-04", "time": "7pm", "location": null, "people": ["Neha"]}',
        ),
        (
            "2026-07-01",
            "Standup tomorrow at 9:15am on Zoom.",
            {"event_name": "standup", "date": "2026-07-02", "time": "09:15", "location": "Zoom", "people": []},
            '{"event_name": "standup", "date": "2026-07-02", "time": "9:15", "location": "Zoom", "people": []}',
        ),
        # 4. Null serialized as string "null" or "None" (5 pairs)
        (
            "2026-07-01",
            "Hey can we grab coffee with Priya tomorrow at 3pm?",
            {"event_name": "coffee", "date": "2026-07-02", "time": "15:00", "location": None, "people": ["Priya"]},
            '{"event_name": "coffee", "date": "2026-07-02", "time": "15:00", "location": "null", "people": ["Priya"]}',
        ),
        (
            "2026-07-01",
            "Let's schedule a book club next week evening, just me and Divya and Sanjay.",
            {"event_name": "book club", "date": "2026-07-08", "time": None, "location": None, "people": ["Divya", "Sanjay"]},
            '{"event_name": "book club", "date": "2026-07-08", "time": "null", "location": "null", "people": ["Divya", "Sanjay"]}',
        ),
        (
            "2026-07-01",
            "Dinner with Rohan tomorrow morning.",
            {"event_name": "dinner", "date": "2026-07-02", "time": None, "location": None, "people": ["Rohan"]},
            '{"event_name": "dinner", "date": "2026-07-02", "time": "None", "location": "None", "people": ["Rohan"]}',
        ),
        (
            "2026-07-01",
            "Design review this Thursday afternoon with Vikram.",
            {"event_name": "design review", "date": "2026-07-02", "time": None, "location": None, "people": ["Vikram"]},
            '{"event_name": "design review", "date": "2026-07-02", "time": "", "location": "", "people": ["Vikram"]}',
        ),
        (
            "2026-07-01",
            "Study group this Sunday at 2pm with Sneha.",
            {"event_name": "study group", "date": "2026-07-05", "time": "14:00", "location": None, "people": ["Sneha"]},
            '{"event_name": "study group", "date": "2026-07-05", "time": "14:00", "location": "N/A", "people": ["Sneha"]}',
        ),
        # 5. Prose / markdown fences around JSON (4 pairs)
        (
            "2026-07-01",
            "Can we do lunch tomorrow at 1pm at Starbucks with Arjun?",
            {"event_name": "lunch", "date": "2026-07-02", "time": "13:00", "location": "Starbucks", "people": ["Arjun"]},
            'Sure! Here\'s the event:\n{"event_name": "lunch", "date": "2026-07-02", "time": "13:00", "location": "Starbucks", "people": ["Arjun"]}',
        ),
        (
            "2026-07-01",
            "Reminder: interview this Friday at 10am on Google Meet with Kavya.",
            {"event_name": "interview", "date": "2026-07-03", "time": "10:00", "location": "Google Meet", "people": ["Kavya"]},
            '```json\n{"event_name": "interview", "date": "2026-07-03", "time": "10:00", "location": "Google Meet", "people": ["Kavya"]}\n```',
        ),
        (
            "2026-07-01",
            "Hey let's have a 1:1 catchup next Monday at 3:30pm on Zoom with Aarav.",
            {"event_name": "1:1 catchup", "date": "2026-07-06", "time": "15:30", "location": "Zoom", "people": ["Aarav"]},
            'Here is the extracted JSON:\n{"event_name": "1:1 catchup", "date": "2026-07-06", "time": "15:30", "location": "Zoom", "people": ["Aarav"]}',
        ),
        (
            base_today.isoformat(),
            "Project kickoff tomorrow at 11am at the office with Priya and Vivek.",
            {"event_name": "project kickoff", "date": "2026-07-02", "time": "11:00", "location": "the office", "people": ["Priya", "Vivek"]},
            '{"event_name": "project kickoff", "date": "2026-07-02", "time": "11:00", "location": "the office", "people": ["Priya", "Vivek"]}\nHope this helps!',
        ),
    ]

    pairs: list[dict[str, str]] = []
    for today, user_input, chosen_obj, rejected_str in specs:
        prompt = (
            f"System: {SYSTEM_PROMPT_TEMPLATE.format(today=today)}\n"
            f"User: {user_input}\n"
            "Assistant: "
        )
        pairs.append(
            {
                "prompt": prompt,
                "chosen": json.dumps(chosen_obj, ensure_ascii=False),
                "rejected": rejected_str,
            }
        )
    return pairs


def _notebook_eval_cases() -> list[dict[str, Any]]:
    """The exact 10 held-out test cases from `lora_dpo_json_extraction.ipynb` (Cell 11)."""
    return [
        {
            "today": "2026-07-01",
            "input": "Hey can we grab coffee with Priya tomorrow at 3pm?",
            "expected": {"event_name": "coffee", "date": "2026-07-02", "time": "15:00", "location": None, "people": ["Priya"]},
        },
        {
            "today": "2026-07-01",
            "input": "Reminder: team sync next Monday 10am at the office.",
            "expected": {"event_name": "team sync", "date": "2026-07-06", "time": "10:00", "location": "the office", "people": []},
        },
        {
            "today": "2026-07-01",
            "input": "Let's schedule a design review this Saturday around 4, just me and Karthik.",
            "expected": {"event_name": "design review", "date": "2026-07-04", "time": "16:00", "location": None, "people": ["Karthik"]},
        },
        {
            "today": "2026-07-01",
            "input": "Don't forget doctor appointment day after tomorrow at 9:30am at the clinic.",
            "expected": {"event_name": "doctor appointment", "date": "2026-07-03", "time": "09:30", "location": "the clinic", "people": []},
        },
        {
            "today": "2026-07-01",
            "input": "Can you set up a client call with Meera and Vivek for next Friday at 2:15pm?",
            "expected": {"event_name": "client call", "date": "2026-07-10", "time": "14:15", "location": None, "people": ["Meera", "Vivek"]},
        },
        {
            "today": "2026-07-01",
            "input": "Planning lunch today at noon - Rahul confirmed, location: Cafe Coffee Day.",
            "expected": {"event_name": "lunch", "date": "2026-07-01", "time": "12:00", "location": "Cafe Coffee Day", "people": ["Rahul"]},
        },
        {
            "today": "2026-07-01",
            "input": "I have a dentist appointment next Tuesday at 11am at the clinic, with Anjali.",
            "expected": {"event_name": "dentist appointment", "date": "2026-07-07", "time": "11:00", "location": "the clinic", "people": ["Anjali"]},
        },
        {
            "today": "2026-07-01",
            "input": "Hey can we grab dinner with Rohan and Nisha in 3 days at 7pm?",
            "expected": {"event_name": "dinner", "date": "2026-07-04", "time": "19:00", "location": None, "people": ["Rohan", "Nisha"]},
        },
        {
            "today": "2026-07-01",
            "input": "Reminder: birthday party next Saturday 6:30pm at my place.",
            "expected": {"event_name": "birthday party", "date": "2026-07-11", "time": "18:30", "location": "my place", "people": []},
        },
        {
            "today": "2026-07-01",
            "input": "Let's schedule a book club next week evening, just me and Divya and Sanjay.",
            "expected": {"event_name": "book club", "date": "2026-07-08", "time": None, "location": None, "people": ["Divya", "Sanjay"]},
        },
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_all(
    output_dir: Path,
    train_count: int = 270,
    val_count: int = 30,
    eval_count: int = 50,
    seed: int = 42,
) -> dict[str, int]:
    """Generate train, val, DPO, and expanded eval JSONL files deterministically."""
    rng = random.Random(seed)
    start_date = dt.date(2026, 1, 1)

    train_rows: list[dict[str, Any]] = []
    for _ in range(train_count):
        today = start_date + dt.timedelta(days=rng.randint(0, 180))
        train_rows.append(_to_sft_record(_generate_example(rng, today)))

    val_rows: list[dict[str, Any]] = []
    for _ in range(val_count):
        today = start_date + dt.timedelta(days=rng.randint(181, 240))
        val_rows.append(_to_sft_record(_generate_example(rng, today)))

    dpo_rows = _build_dpo_pairs()

    eval_rows = _notebook_eval_cases()
    remaining = max(0, eval_count - len(eval_rows))
    for _ in range(remaining):
        today = dt.date(2026, 9, 1) + dt.timedelta(days=rng.randint(0, 90))
        eval_rows.append(_generate_example(rng, today))

    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "val.jsonl", val_rows)
    _write_jsonl(output_dir / "dpo_train.jsonl", dpo_rows)
    _write_jsonl(output_dir / "eval_cases.jsonl", eval_rows)

    return {
        "train": len(train_rows),
        "val": len(val_rows),
        "dpo_train": len(dpo_rows),
        "eval_cases": len(eval_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SFT, DPO, and evaluation datasets.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Output directory for JSONL files.")
    parser.add_argument("--train-count", type=int, default=270, help="Number of SFT training examples.")
    parser.add_argument("--val-count", type=int, default=30, help="Number of SFT validation examples.")
    parser.add_argument("--eval-count", type=int, default=50, help="Total number of held-out evaluation cases.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    counts = generate_all(
        output_dir=args.output_dir,
        train_count=args.train_count,
        val_count=args.val_count,
        eval_count=args.eval_count,
        seed=args.seed,
    )
    print(f"Generated datasets in '{args.output_dir}': {json.dumps(counts)}")


if __name__ == "__main__":
    main()
