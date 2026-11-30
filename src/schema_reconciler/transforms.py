"""Deterministic value normalisers.

The LLM never rewrites cell values. It only picks *which* canonical field a column
maps to (and, for enums, which allowed value a raw label means). Every actual value
change happens here, in plain code, so the same input always gives the same output.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any


class TransformError(ValueError):
    pass


NULL_TOKENS = {"", "null", "none", "nan", "n/a", "na", "-", "--", "?", "nil", "undefined", "#n/a", "(blank)"}

_WS = re.compile(r"\s+")


def is_null(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return str(v).strip().lower() in NULL_TOKENS


def clean_str(v: Any) -> str:
    return _WS.sub(" ", str(v)).strip()


def norm_key(v: Any) -> str:
    """Aggressive key for label comparison: casefold, alphanumerics only."""
    return re.sub(r"[^0-9a-z]+", "", clean_str(v).casefold())


# --------------------------------------------------------------------------- strings


def t_identity(v: Any, **_: Any) -> Any:
    return v


def t_trim(v: Any, **_: Any) -> str:
    return clean_str(v)


def t_lower(v: Any, **_: Any) -> str:
    return clean_str(v).lower()


def t_upper(v: Any, **_: Any) -> str:
    return clean_str(v).upper()


def t_title(v: Any, **_: Any) -> str:
    return clean_str(v).title()


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")


def t_email(v: Any, **_: Any) -> str:
    s = clean_str(v).lower()
    s = s.removeprefix("mailto:").strip("<>")
    if not EMAIL_RE.match(s):
        raise TransformError("invalid email")
    return s


# --------------------------------------------------------------------------- phone

_EXT_RE = re.compile(r"(?i)\s*(?:ext\.?|x)\s*\d+$")


def t_phone(v: Any, default_country_code: str | int | None = None, **_: Any) -> str:
    s = _EXT_RE.sub("", clean_str(v))
    international = s.startswith("+") or s.startswith("00")
    digits = re.sub(r"\D", "", s)
    if s.startswith("00"):
        digits = digits[2:]
    if not 7 <= len(digits) <= 15:
        raise TransformError("phone must have 7-15 digits")
    if international:
        return "+" + digits
    if default_country_code:
        cc = str(default_country_code).lstrip("+")
        if digits.startswith("0"):
            return f"+{cc}{digits.lstrip('0')}"
        if digits.startswith(cc) and len(digits) > 10:
            return "+" + digits
        return f"+{cc}{digits}"
    return digits


# --------------------------------------------------------------------------- dates

_TIME_SUFFIXES = ["", " %H:%M", " %H:%M:%S", " %I:%M %p", " %I:%M:%S %p"]
_FIXED = [
    "%Y/%m/%d",
    "%Y.%m.%d",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%d-%b-%Y",
    "%d-%b-%y",
    "%a, %d %b %Y",
    "%A, %B %d, %Y",
]
_MDY = ["%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y", "%m.%d.%Y"]
_DMY = ["%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d.%m.%Y", "%d.%m.%y"]


def _formats(dayfirst: bool) -> list[str]:
    base = _FIXED + (_DMY + _MDY if dayfirst else _MDY + _DMY)
    return [f + t for f in base for t in _TIME_SUFFIXES]


_FORMATS_DF = _formats(True)
_FORMATS_MF = _formats(False)


_DATE_WORDS = re.compile(
    r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?|\b(?:am|pm)\b"
)


def _looks_datey(s: str) -> bool:
    """Cheap filter so non-dates never reach the ~300 strptime formats."""
    if len(s) > 40 or "@" in s or not re.search(r"\d", s):
        return False
    return not re.search(r"[A-Za-z]", _DATE_WORDS.sub("", s))


def parse_datetime(v: Any, dayfirst: bool = False) -> datetime:
    s = clean_str(v)
    s = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", s, flags=re.I)
    s = re.sub(r"\s*,\s*", ", ", s)
    if re.fullmatch(r"\d{10}", s):
        return datetime.fromtimestamp(int(s), tz=UTC)
    if re.fullmatch(r"\d{13}", s):
        return datetime.fromtimestamp(int(s) / 1000, tz=UTC)
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00").replace(" UTC", "+00:00"))
    except ValueError:
        pass
    if not _looks_datey(s):
        raise TransformError("unrecognised date")
    for fmt in _FORMATS_DF if dayfirst else _FORMATS_MF:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise TransformError("unrecognised date")


def t_date(v: Any, dayfirst: bool = False, **_: Any) -> str:
    return parse_datetime(v, dayfirst).date().isoformat()


def t_datetime(v: Any, dayfirst: bool = False, **_: Any) -> str:
    return parse_datetime(v, dayfirst).isoformat()


_NUMERIC_DATE_RE = re.compile(r"^\s*(\d{1,2})([/.\-])(\d{1,2})\2(\d{2,4})\b")


def infer_date_params(values: list[Any]) -> tuple[dict, list[str]]:
    """Decide day-first vs month-first ONCE per column from unambiguous values."""
    df_votes = mf_votes = dotted = numeric = 0
    for v in values:
        m = _NUMERIC_DATE_RE.match(clean_str(v))
        if not m:
            continue
        numeric += 1
        a, sep, b = int(m.group(1)), m.group(2), int(m.group(3))
        dotted += sep == "."
        if a > 12 >= b:
            df_votes += 1
        elif b > 12 >= a:
            mf_votes += 1
    if df_votes and mf_votes:
        return {"dayfirst": df_votes > mf_votes}, [
            f"mixed day-first ({df_votes}) and month-first ({mf_votes}) dates; some rows will be wrong"
        ]
    if df_votes:
        return {"dayfirst": True}, []
    if mf_votes:
        return {"dayfirst": False}, []
    if numeric and dotted * 2 >= numeric:
        return {"dayfirst": True}, ["dd.mm vs mm.dd is ambiguous; assumed day-first because of '.' separators"]
    if numeric:
        return {"dayfirst": False}, ["dd/mm vs mm/dd is ambiguous in every row; assumed month-first"]
    return {"dayfirst": False}, []


# --------------------------------------------------------------------------- numbers

_CURRENCY_RE = re.compile(r"(?i)[$€£¥₹]|\b(?:usd|eur|gbp|inr|jpy|cad|aud|chf)\b")


def t_number(v: Any, decimal: str = ".", **_: Any) -> float:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if isinstance(v, float) and not math.isfinite(v):
            raise TransformError("non-finite number")
        return float(v)
    s = clean_str(v)
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg, s = True, s[1:-1]
    s = _CURRENCY_RE.sub("", s)
    s = s.replace(" ", "").replace(" ", "").replace("'", "").rstrip("%")
    if s.endswith("-"):
        neg, s = not neg, s[:-1]
    if decimal == ",":
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        d = Decimal(s)
    except InvalidOperation:
        raise TransformError("not a number") from None
    if not d.is_finite():
        raise TransformError("non-finite number")
    return float(-d if neg else d)


def t_integer(v: Any, decimal: str = ".", **_: Any) -> int:
    f = t_number(v, decimal=decimal)
    if f != int(f):
        raise TransformError("not an integer")
    return int(f)


def infer_number_params(values: list[Any]) -> tuple[dict, list[str]]:
    """Decide whether ',' or '.' is the decimal separator for the whole column."""
    comma = dot = 0
    for v in values:
        s = re.sub(r"[^0-9.,]", "", clean_str(v))
        if not s:
            continue
        has_c, has_d = "," in s, "." in s
        if has_c and has_d:
            if s.rfind(",") > s.rfind("."):
                comma += 1
            else:
                dot += 1
        elif has_c and len(s) - s.rfind(",") - 1 != 3:
            comma += 1
        elif has_d and len(s) - s.rfind(".") - 1 != 3:
            dot += 1
        elif has_d and s.count(".") > 1:
            comma += 1  # 1.234.567 -> thousands dots
        elif has_c and s.count(",") > 1:
            dot += 1
    if comma and dot:
        return {"decimal": "," if comma > dot else "."}, [f"mixed decimal separators (comma={comma}, dot={dot})"]
    return {"decimal": "," if comma > dot else "."}, []


# --------------------------------------------------------------------------- booleans

TRUE_TOKENS = {"true", "t", "yes", "y", "1", "on", "checked", "x", "✓", "si", "oui", "ja", "enabled", "active"}
FALSE_TOKENS = {"false", "f", "no", "n", "0", "off", "unchecked", "disabled", "inactive", "nein", "non"}


def t_boolean(v: Any, **_: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = clean_str(v).casefold()
    if s in TRUE_TOKENS:
        return True
    if s in FALSE_TOKENS:
        return False
    raise TransformError("not a boolean")


# --------------------------------------------------------------------------- enums


def t_enum(v: Any, value_map: dict[str, str | None] | None = None, **_: Any) -> str | None:
    value_map = value_map or {}
    s = clean_str(v)
    if s in value_map:
        return value_map[s]
    key = norm_key(s)
    for raw, canon in value_map.items():
        if norm_key(raw) == key:
            return canon
    raise TransformError("unmapped enum value")


TRANSFORMS: dict[str, Callable[..., Any]] = {
    "identity": t_identity,
    "trim": t_trim,
    "lower": t_lower,
    "upper": t_upper,
    "title": t_title,
    "email": t_email,
    "phone": t_phone,
    "date": t_date,
    "datetime": t_datetime,
    "number": t_number,
    "integer": t_integer,
    "boolean": t_boolean,
    "enum": t_enum,
}

DEFAULT_TRANSFORM = {
    "string": "trim",
    "email": "email",
    "phone": "phone",
    "date": "date",
    "datetime": "datetime",
    "number": "number",
    "integer": "integer",
    "boolean": "boolean",
    "enum": "enum",
}
