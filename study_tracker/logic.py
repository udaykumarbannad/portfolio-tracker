from datetime import date, datetime, timedelta

WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

STUDY_TARGET_PCT = 80.0


def parse_time(value):
    """'HH:MM' -> datetime.time, or None."""
    if not value:
        return None
    return datetime.strptime(value, "%H:%M").time()


def week_start(d):
    """Monday of the week containing date d."""
    return d - timedelta(days=d.weekday())


def week_dates(start):
    """List of 7 dates, Monday through Sunday, starting at `start`."""
    return [start + timedelta(days=i) for i in range(7)]


def sleep_hours(bedtime_str, woke_at_str):
    """Hours slept between a previous-night bedtime and a wake time.
    Handles the overnight wrap (bedtime before midnight, wake after)."""
    bedtime = parse_time(bedtime_str)
    woke_at = parse_time(woke_at_str)
    if bedtime is None or woke_at is None:
        return None
    bed_minutes = bedtime.hour * 60 + bedtime.minute
    wake_minutes = woke_at.hour * 60 + woke_at.minute
    if wake_minutes <= bed_minutes:
        duration = (24 * 60 - bed_minutes) + wake_minutes
    else:
        duration = wake_minutes - bed_minutes
    return round(duration / 60, 2)


def is_late_wake(woke_at_str, wake_by_str):
    woke_at = parse_time(woke_at_str)
    wake_by = parse_time(wake_by_str)
    if woke_at is None or wake_by is None:
        return False
    return woke_at > wake_by


def compute_week_review(settings, days_by_date, tasks):
    """days_by_date: {date_str: {woke_at, bedtime, phone_hours}}
    tasks: list of {date, done, ...} for the week."""
    total_tasks = len(tasks)
    done_tasks = sum(1 for t in tasks if t["done"])
    study_pct = round((done_tasks / total_tasks) * 100, 1) if total_tasks else None

    sleep_values = []
    phone_values = []
    late_days = 0
    logged_days = 0

    for day in days_by_date.values():
        if day.get("woke_at") or day.get("bedtime") or day.get("phone_hours") is not None:
            logged_days += 1
        sh = sleep_hours(day.get("bedtime"), day.get("woke_at"))
        if sh is not None:
            sleep_values.append(sh)
        if day.get("phone_hours") is not None:
            phone_values.append(day["phone_hours"])
        if is_late_wake(day.get("woke_at"), settings["wake_by"]):
            late_days += 1

    avg_sleep = round(sum(sleep_values) / len(sleep_values), 2) if sleep_values else None
    avg_phone = round(sum(phone_values) / len(phone_values), 2) if phone_values else None

    return {
        "logged_days": logged_days,
        "total_tasks": total_tasks,
        "done_tasks": done_tasks,
        "study_pct": study_pct,
        "study_off": study_pct is not None and study_pct < STUDY_TARGET_PCT,
        "avg_sleep": avg_sleep,
        "sleep_off": avg_sleep is not None and avg_sleep < settings["sleep_goal_hours"],
        "avg_phone": avg_phone,
        "phone_off": avg_phone is not None and avg_phone > settings["phone_limit_hours"],
        "late_days": late_days,
        "late_off": late_days > 0,
    }


def generate_focus_text(review, settings):
    if review["logged_days"] == 0:
        return "No days logged yet this week — fill in the daily log to get a focus for next week."

    notes = []

    if review["phone_off"] and review["study_off"]:
        notes.append(
            f"Phone use is averaging {review['avg_phone']}h/day against a "
            f"{settings['phone_limit_hours']}h limit, and study completion is only "
            f"{review['study_pct']}% — phone time looks like it's eating into study time. "
            "Cap phone sessions before starting each study block next week."
        )
    elif review["phone_off"]:
        notes.append(
            f"Phone use averaged {review['avg_phone']}h/day, above your "
            f"{settings['phone_limit_hours']}h limit. Bring it back under target next week."
        )

    if review["late_off"]:
        if review["late_days"] >= 3:
            notes.append(
                f"Woke late on {review['late_days']} of {review['logged_days']} logged days — "
                "this is becoming a pattern. Reset the bedtime routine before the next tight week."
            )
        else:
            notes.append(
                f"Woke late on {review['late_days']} day(s). Keep an eye on it so it doesn't "
                "become a pattern."
            )

    if review["sleep_off"]:
        notes.append(
            f"Average sleep was {review['avg_sleep']}h, below your "
            f"{settings['sleep_goal_hours']}h goal. Prioritize wind-down time next week."
        )

    if review["study_off"] and not review["phone_off"]:
        notes.append(
            f"Study completion was {review['study_pct']}%, below the {STUDY_TARGET_PCT:.0f}% target. "
            "Review which tasks got blocked and why."
        )

    if not notes:
        notes.append(
            "All four targets were on track this week — keep the same routine going into next week."
        )

    return " ".join(notes)
