"""Deterministic tools for the Campus Assistant (no LLM involved).

1. calculate_gpa_cgpa  - FAST-NUCES grade scale, SGPA and updated CGPA.
2. calculate_academic_date - elapsed days/weeks and deadline-window check.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

GRADE_POINTS: dict[str, float] = {
    "A+": 4.00, "A": 4.00, "A-": 3.67,
    "B+": 3.33, "B": 3.00, "B-": 2.67,
    "C+": 2.33, "C": 2.00, "C-": 1.67,
    "D+": 1.33, "D": 1.00, "F": 0.00, "FA": 0.00,
}
# Grades the university excludes from SGPA/CGPA (withdrawn, incomplete, continuing research).
EXCLUDED_GRADES = {"W", "I", "CR"}

DATE_FORMATS = (
    "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d %B %Y", "%d %b %Y",
    "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y", "%Y/%m/%d",
)


def calculate_gpa_cgpa(courses: list[dict], prev_cgpa: float | None = None,
                       prev_credits: int | None = None) -> dict:
    """Compute SGPA for the given courses and the updated CGPA.

    Each course is {"name": str (optional), "credits": int|float, "grade": str}.
    CGPA = (prev_cgpa * prev_credits + semester quality points)
           / (prev_credits + semester credits); without history CGPA == SGPA.
    """
    if not courses:
        return {"error": "No courses were provided."}
    if (prev_cgpa is None) != (prev_credits is None):
        return {"error": "prev_cgpa and prev_credits must be provided together."}
    if prev_cgpa is not None and not (0.0 <= float(prev_cgpa) <= 4.0):
        return {"error": "prev_cgpa must be between 0.00 and 4.00."}
    if prev_credits is not None and prev_credits < 0:
        return {"error": "prev_credits cannot be negative."}

    breakdown = []
    total_credits = 0.0
    quality_points = 0.0
    for i, course in enumerate(courses, start=1):
        grade = str(course.get("grade", "")).strip().upper()
        if grade in EXCLUDED_GRADES:
            breakdown.append({"name": course.get("name") or f"Course {i}", "grade": grade,
                              "excluded": True})
            continue
        if grade not in GRADE_POINTS:
            return {"error": f"Unknown grade '{course.get('grade')}' for course {i}. "
                             f"Valid grades: {', '.join(GRADE_POINTS)}."}
        try:
            credits = float(course.get("credits"))
        except (TypeError, ValueError):
            return {"error": f"Invalid credit hours for course {i}."}
        if credits <= 0:
            return {"error": f"Credit hours must be positive for course {i}."}
        points = GRADE_POINTS[grade]
        total_credits += credits
        quality_points += points * credits
        breakdown.append({"name": course.get("name") or f"Course {i}", "credits": credits,
                          "grade": grade, "grade_points": points})

    if total_credits == 0:
        return {"error": "All courses have excluded grades (W/I/CR); nothing to compute."}
    sgpa = quality_points / total_credits
    if prev_cgpa is not None and prev_credits is not None and prev_credits > 0:
        cumulative_credits = float(prev_credits) + total_credits
        cgpa = (float(prev_cgpa) * float(prev_credits) + quality_points) / cumulative_credits
    else:
        cumulative_credits = total_credits
        cgpa = sgpa

    def as_int(x: float) -> int | float:
        return int(x) if float(x).is_integer() else round(x, 2)

    return {
        "sgpa": round(sgpa, 2),
        "total_credits": as_int(total_credits),
        "quality_points": round(quality_points, 2),
        "cgpa": round(cgpa, 2),
        "cumulative_credits": as_int(cumulative_credits),
        "breakdown": breakdown,
    }


def _parse_date(value: str) -> date:
    text = str(value).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Could not parse date '{value}'. Use YYYY-MM-DD.")


def calculate_academic_date(query_date: str, anchor_date: str, window_days: int) -> dict:
    """Check whether query_date falls inside [anchor_date, anchor_date + window_days].

    Example: anchor = semester start, window_days = withdrawal period length.
    """
    try:
        query = _parse_date(query_date)
        anchor = _parse_date(anchor_date)
        window = int(window_days)
    except (ValueError, TypeError) as exc:
        return {"error": str(exc)}
    if window < 0:
        return {"error": "window_days cannot be negative."}

    days_elapsed = (query - anchor).days
    deadline = anchor + timedelta(days=window)
    days_remaining = (deadline - query).days
    weeks_elapsed = round(days_elapsed / 7, 2)
    within = 0 <= days_elapsed <= window

    if days_elapsed < 0:
        explanation = (f"{query.isoformat()} is {abs(days_elapsed)} day(s) BEFORE the anchor date "
                       f"{anchor.isoformat()}, so the {window}-day window has not started yet.")
    elif within:
        explanation = (f"{query.isoformat()} is {days_elapsed} day(s) ({weeks_elapsed} weeks) after "
                       f"{anchor.isoformat()}; the {window}-day window ends on {deadline.isoformat()}, "
                       f"leaving {days_remaining} day(s). It is WITHIN the deadline.")
    else:
        explanation = (f"{query.isoformat()} is {days_elapsed} day(s) ({weeks_elapsed} weeks) after "
                       f"{anchor.isoformat()}; the {window}-day window ended on {deadline.isoformat()} "
                       f"({abs(days_remaining)} day(s) ago). It is OUTSIDE the deadline.")
    return {
        "query_date": query.isoformat(),
        "anchor_date": anchor.isoformat(),
        "window_days": window,
        "days_elapsed": days_elapsed,
        "weeks_elapsed": weeks_elapsed,
        "full_weeks_elapsed": days_elapsed // 7 if days_elapsed >= 0 else None,
        "deadline_date": deadline.isoformat(),
        "days_remaining": days_remaining,
        "within_deadline": within,
        "explanation": explanation,
    }


TOOL_REGISTRY = {
    "calculate_gpa_cgpa": calculate_gpa_cgpa,
    "calculate_academic_date": calculate_academic_date,
}


def run_tool(name: str, args: dict) -> dict:
    """Dispatch helper used by the tool agent."""
    func = TOOL_REGISTRY.get(name)
    if func is None:
        return {"error": f"Unknown tool '{name}'."}
    try:
        return func(**args)
    except TypeError as exc:
        return {"error": f"Bad arguments for {name}: {exc}"}


if __name__ == "__main__":
    print(calculate_gpa_cgpa(
        [{"name": "DS", "credits": 3, "grade": "A-"}, {"name": "DB", "credits": 4, "grade": "B+"}],
        prev_cgpa=3.2, prev_credits=60))
    print(calculate_academic_date("2026-03-15", "2026-02-02", 28))