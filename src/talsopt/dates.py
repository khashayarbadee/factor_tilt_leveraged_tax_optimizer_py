from datetime import date, timedelta

EPOCH = date(1970, 1, 1)


def days_from_iso(value: str) -> int:
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError(f"Invalid ISO date: {value}")
    return (parsed - EPOCH).days


def iso_from_days(day: int) -> str:
    return (EPOCH + timedelta(days=int(day))).isoformat()


def weekday(day: int) -> int:
    return (int(day) + 3) % 7


def weekday_dates(start: int, count: int) -> list[int]:
    dates = []
    day = start
    while len(dates) < count:
        if weekday(day) < 5:
            dates.append(day)
        day += 1
    return dates
