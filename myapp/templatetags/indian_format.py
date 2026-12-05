"""Django template filters for Indian Rupee comma grouping."""

from __future__ import annotations

from django import template

register = template.Library()


@register.filter(name="inr")
def format_inr(value: object) -> str:
    """Format a number using Indian numbering commas (e.g. 1500000 -> 15,00,000)."""
    if value is None or value == "":
        return "0"
    try:
        num = round(float(str(value).replace(",", "")))
    except (ValueError, TypeError):
        return str(value)

    sign = "-" if num < 0 else ""
    digits = str(abs(num))
    if len(digits) <= 3:
        return f"{sign}{digits}"

    last_three = digits[-3:]
    rest = digits[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return f"{sign}{','.join(reversed(groups))},{last_three}"
