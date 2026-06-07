"""Visual-zone (VIZ) field extraction and MRZ merge.

The VIZ is the "human-readable" portion of the passport above the MRZ. It
contains a few fields that the MRZ doesn't carry, most usefully:
  - place of birth
  - issuing authority
  - date of issue (TD3 has it visually but not in the MRZ)

Our approach is geometric: find OCR lines whose text matches a known label
in any of several languages, then look for the nearest value box below or
to the right. We then merge with the MRZ result, preferring MRZ for the
fields it carries (it's check-digit-validated).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from app.services.mrz import MrzData
from app.services.ocr_engine import OcrLine


# ---- Multi-language label dictionary ------------------------------------

# We match labels case-insensitively after stripping punctuation. Each entry
# is a list of substring tokens; we match on the *first* occurrence.
LABELS: dict[str, list[str]] = {
    "document_type": [
        "document type",
        "type of document",
        "tipo de documento",
        "tipo documento",
        "travel document",
        "reisepass",
        "passeport",
        "passport",
        "carte d identite",
        "carte d'identité",
        "identity card",
        "residence permit",
        "titulo de viaje",
    ],
    "surname": [
        "surname", "nom", "apellido", "apellidos", "nachname",
        "familienname", "cognome", "sobrenome", "фамилия", "姓",
    ],
    "given_names": [
        "given names", "given name", "prenom", "prenoms", "prénom", "prénoms",
        "vornamen", "vorname", "given", "nombres", "nombre", "имя", "名",
    ],
    "nationality": [
        "nationality", "nationalite", "nationalité", "staatsangehorigkeit",
        "staatsangehörigkeit", "nazionalita", "nacionalidad",
        "национальность", "国籍",
        "citizenship", "citoyennete", "citoyenneté", "cittadinanza",
        "nationalitat", "nationalität",
    ],
    "date_of_birth": [
        "date of birth", "date de naissance", "geburtstag", "geburtsdatum",
        "data di nascita", "fecha de nacimiento", "дата рождения",
        "出生日期", "出生", "fechadenacimiento",
    ],
    "place_of_birth": [
        "place of birth", "lieu de naissance", "geburtsort",
        "luogo di nascita", "lugar de nacimiento", "место рождения",
        "出生地",
    ],
    "sex": [
        "sex", "sexe", "geschlecht", "sesso", "sexo", "пол", "性别",
    ],
    "date_of_issue": [
        "date of issue", "date de delivrance", "date de délivrance",
        "ausstellungsdatum", "data di rilascio", "fecha de expedicion",
        "fecha de expedición", "дата выдачи", "签发日期",
    ],
    "date_of_expiry": [
        "date of expiry", "date d'expiration", "date d expiration",
        "gultig bis", "gültig bis", "data di scadenza", "fecha de caducidad",
        "дата истечения", "有效期至",
        "valid until", "valid thru", "expires", "expiry", "date dexpiration",
        "a validite", "caducidad", "date de fin de validite",
    ],
    "document_number": [
        "passport no", "passport no.", "passport number", "passeport",
        "passnummer", "pass-nr", "passnr", "no. du passeport",
        "document no", "document number", "no. du document",
        "номер паспорта", "护照号",
        "reisepass", "reisepassnr", "reisepass-nr", "travel document",
        "numero de passeport", "numéro du passeport", "dokumentnummer",
        "doc. no", "doc no", "id no", "id number", "ausweisnr",
        "carte de identite", "carte d identité", "numero documento",
    ],
    "issuing_authority": [
        "authority", "autorite", "autorité", "behorde", "behörde",
        "autoridad", "issuing authority", "jurisdiction", "власти",
    ],
}


# Regex to strip diacritics-free, punctuation-free comparison form.
_LABEL_NORM_RE = re.compile(r"[^a-zа-я\u4e00-\u9fff\s]", re.IGNORECASE)


def _normalise(text: str) -> str:
    """Lower-case + strip punctuation for tolerant label matching."""
    return _LABEL_NORM_RE.sub(" ", text).strip().lower()


# ---- Date parsing -------------------------------------------------------


# Months in several languages -> month number. Three-letter forms work for
# nearly every passport label we've seen.
_MONTH_MAP: dict[str, int] = {
    "jan": 1, "ene": 1, "janv": 1, "januar": 1,
    "feb": 2, "fev": 2, "fevr": 2, "februar": 2,
    "mar": 3, "mär": 3, "marz": 3, "marzo": 3,
    "apr": 4, "abr": 4, "avr": 4, "april": 4,
    "may": 5, "mai": 5, "maj": 5, "mayo": 5,
    "jun": 6, "juin": 6, "juni": 6,
    "jul": 7, "juil": 7, "juli": 7,
    "aug": 8, "ago": 8, "aout": 8, "août": 8,
    "sep": 9, "sept": 9, "set": 9,
    "oct": 10, "okt": 10, "out": 10,
    "nov": 11, "noi": 11,
    "dec": 12, "dez": 12, "dic": 12, "déc": 12,
}


def _parse_date(text: str) -> str | None:
    """Best-effort parse of a date label-value into ISO YYYY-MM-DD.

    Handles formats we observed on the sample docs:
      "12 Feb 1943", "04 OCT 2019", "08 JAN /JAN 85"
      "15/02/1978", "13.02.1969", "01.01.2002"
      "11 JUN 2025", "1 FEB 2000"
    """
    if not text:
        return None
    s = text.strip()
    # Drop trailing parenthesised noise.
    s = re.sub(r"\(.*?\)", "", s).strip()

    # Numeric DD[./-]MM[./-]YY(YY)
    m = re.match(r"^\s*(\d{1,2})[./\- ](\d{1,2})[./\- ](\d{2,4})\s*$", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y = _expand_two_digit_year(y, future=False)
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            return None

    # YYYY[./-]MM[./-]DD
    m = re.match(r"^\s*(\d{4})[./\- ](\d{1,2})[./\- ](\d{1,2})\s*$", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            return None

    # Day Month Year, e.g. "12 Feb 1943" or "04 OCT 2019".
    # Also "08 JAN /JAN 85" (UK travel doc) -> we take the first month token.
    m = re.match(r"^\s*(\d{1,2})\s*[/\- ]?\s*([A-Za-zÀ-ÿ]+)[^\d]*?(\d{2,4})\s*$", s)
    if m:
        d = int(m.group(1))
        mo_token = m.group(2)[:4].lower()
        y = int(m.group(3))
        mo = _MONTH_MAP.get(mo_token) or _MONTH_MAP.get(mo_token[:3])
        if mo:
            if y < 100:
                y = _expand_two_digit_year(y, future=False)
            try:
                return date(y, mo, d).isoformat()
            except ValueError:
                return None
    return None


def _expand_two_digit_year(yy: int, *, future: bool) -> int:
    """ICAO-style two-digit year expansion."""
    if future:
        return 2000 + yy
    current_yy = date.today().year % 100
    return 2000 + yy if yy <= current_yy + 5 else 1900 + yy


# ---- Geometry: find values for labels -----------------------------------


def _is_label(line: OcrLine, all_label_tokens: set[str]) -> bool:
    """True if a line text matches any known label token."""
    norm = _normalise(line.text)
    return any(token in norm for token in all_label_tokens)


def _find_label_line(field: str, lines: list[OcrLine]) -> OcrLine | None:
    """Find the OCR line whose text contains a label keyword for `field`."""
    tokens = LABELS.get(field, [])
    for line in lines:
        norm = _normalise(line.text)
        for token in tokens:
            # We require a word-ish match: substring on a normalised string.
            # Cheap and works for the labels we see on real passports.
            if token in norm:
                return line
    return None


def _value_for_label(
    label: OcrLine, lines: list[OcrLine], skip: set[int]
) -> OcrLine | None:
    """Return the OCR line that is most likely the *value* for `label`.

    We prefer text below the label within a tight column, then text to the
    right within the same row. We skip lines flagged as labels themselves.
    """
    label_h = max(label.y_max - label.y_min, 1.0)
    label_w = max(label.x_max - label.x_min, 1.0)

    candidates: list[tuple[float, OcrLine]] = []
    for i, line in enumerate(lines):
        if i in skip or line is label:
            continue
        # Candidate must not look like a label itself.
        if _normalise(line.text) == _normalise(label.text):
            continue

        dy = line.cy - label.cy
        dx = line.cx - label.cx

        below = (
            dy > 0
            and dy < 4 * label_h
            and abs(line.cx - label.cx) < 2.5 * label_w
        )
        right = (
            dx > 0.2 * label_w
            and dx < 8 * label_w
            and abs(dy) < label_h
        )
        if not (below or right):
            continue
        # Score: penalise distance, prefer below over right.
        score = (dy ** 2 + (dx * 0.6) ** 2) ** 0.5
        if not below:
            score *= 1.5  # mild preference for "below" matches
        candidates.append((score, line))

    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0])
    return candidates[0][1]


# ---- Public API ---------------------------------------------------------


@dataclass
class VizFields:
    """Fields read from the visual zone."""

    document_type: str = ""
    surname: str = ""
    given_names: str = ""
    nationality: str = ""
    date_of_birth: str | None = None
    place_of_birth: str = ""
    sex: str = ""
    date_of_issue: str | None = None
    date_of_expiry: str | None = None
    document_number: str = ""
    issuing_authority: str = ""


def extract_viz(lines: list[OcrLine]) -> VizFields:
    """Extract structured fields from the VIZ via label heuristics."""
    # Pre-compute which lines look like labels. We use this set to avoid
    # picking up label text as values.
    all_tokens: set[str] = set()
    for vals in LABELS.values():
        all_tokens.update(vals)
    label_indices = {i for i, l in enumerate(lines) if _is_label(l, all_tokens)}

    out = VizFields()

    for field in LABELS.keys():
        label = _find_label_line(field, lines)
        if not label:
            continue
        value = _value_for_label(label, lines, skip=label_indices)
        if not value:
            continue
        text = value.text.strip()

        if field in ("date_of_birth", "date_of_issue", "date_of_expiry"):
            parsed = _parse_date(text)
            setattr(out, field, parsed)
        elif field == "sex":
            t = text.upper().strip()
            if "M" in t and "F" not in t:
                out.sex = "M"
            elif "F" in t and "M" not in t:
                out.sex = "F"
            elif t == "X" or t.startswith("X "):
                out.sex = "X"
            else:
                out.sex = ""
        else:
            setattr(out, field, text)

    return out


# ---- Merge MRZ + VIZ ----------------------------------------------------


@dataclass
class MergedFields:
    """Final merged fields - MRZ takes priority for canonical entries."""

    document_type: str = ""
    issuing_country: str = ""
    surname: str = ""
    given_names: str = ""
    nationality: str = ""
    date_of_birth: str | None = None
    sex: str = ""
    place_of_birth: str = ""
    date_of_issue: str | None = None
    date_of_expiry: str | None = None
    document_number: str = ""
    issuing_authority: str = ""


def merge(mrz: MrzData | None, viz: VizFields) -> MergedFields:
    """Combine MRZ and VIZ into a single fields object.

    MRZ wins when it has a value for a field (it's check-digit validated).
    VIZ fills in fields the MRZ doesn't carry (place of birth, issuing
    authority, date of issue) and acts as a fallback when MRZ is missing.
    """
    out = MergedFields()
    if mrz is not None:
        out.document_type = mrz.document_type
        out.issuing_country = mrz.issuing_country
        out.surname = mrz.surname
        out.given_names = mrz.given_names
        out.nationality = mrz.nationality
        out.date_of_birth = mrz.date_of_birth
        out.sex = mrz.sex
        out.date_of_expiry = mrz.date_of_expiry
        out.document_number = mrz.document_number

    # VIZ fallbacks for empty MRZ fields and VIZ-only fields.
    if not out.document_type:
        out.document_type = viz.document_type
    if not out.surname:
        out.surname = viz.surname
    if not out.given_names:
        out.given_names = viz.given_names
    if not out.nationality:
        out.nationality = viz.nationality
    if not out.date_of_birth:
        out.date_of_birth = viz.date_of_birth
    if not out.sex:
        out.sex = viz.sex
    if not out.date_of_expiry:
        out.date_of_expiry = viz.date_of_expiry
    if not out.document_number:
        out.document_number = viz.document_number

    out.place_of_birth = viz.place_of_birth
    out.date_of_issue = viz.date_of_issue
    out.issuing_authority = viz.issuing_authority

    return out
