"""ICAO 9303 Machine-Readable Zone (MRZ) detection and parsing.

The MRZ at the bottom of every passport / travel document is a deterministic
self-validating block defined by ICAO Doc 9303. Three layouts are in use:

  * TD3: passports                 - 2 lines x 44 chars
  * TD2: older travel documents    - 2 lines x 36 chars
  * TD1: ID cards / some TDs       - 3 lines x 30 chars

Because the MRZ has fixed positions and check digits, we can extract every
canonical field without label heuristics. We also know which positions must
be digits vs letters, which lets us post-correct common OCR confusions
(O<->0, I<->1, S<->5, B<->8).

This module is pure Python (no GPL deps) and fully unit-testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from app.services.ocr_engine import OcrLine


# ---- Character-level helpers --------------------------------------------

# ICAO 9303 check-digit weights, applied cyclically.
_WEIGHTS = (7, 3, 1)

# Confusions we apply to digit-only and letter-only MRZ positions.
_DIGIT_FIX = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
              "S": "5", "B": "8"}
_LETTER_FIX = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"}


def _char_value(c: str) -> int:
    """Map a MRZ character to its numeric value for check-digit math."""
    if c == "<":
        return 0
    if c.isdigit():
        return int(c)
    if "A" <= c <= "Z":
        return ord(c) - 55  # 'A' -> 10 ... 'Z' -> 35
    # Anything unexpected contributes 0 - keeps the algorithm robust.
    return 0


def compute_check_digit(s: str) -> int:
    """Compute the ICAO 9303 check digit for a string."""
    total = 0
    for i, ch in enumerate(s):
        total += _char_value(ch) * _WEIGHTS[i % 3]
    return total % 10


def _fix_digits(s: str) -> str:
    """Force a string to digits using common OCR confusions."""
    return "".join(_DIGIT_FIX.get(c, c) for c in s)


def _fix_letters(s: str) -> str:
    """Force a string to letters using common OCR confusions."""
    return "".join(_LETTER_FIX.get(c, c) for c in s)


def _country_code(s: str) -> str:
    """Clean a 3-letter MRZ country code.

    Some issuers (Germany historically) pad with `<`, e.g. `D<<`. We strip
    the filler so the response shows just `D`.
    """
    return _fix_letters(s).replace("<", "")


def _clean_mrz_chars(s: str) -> str:
    """Strip everything that isn't a valid MRZ character."""
    s = s.upper().replace(" ", "").replace("\t", "")
    # OCR sometimes reads `<` as guillemets or Latin-1 bytes.
    s = s.replace("«", "<").replace("\u00ab", "<")
    # OCR sometimes reads `<` as `K`, `(`, etc. We only know it's
    # a `<` when the context demands it - we don't blindly replace here. We
    # do drop characters that are clearly not MRZ.
    return re.sub(r"[^A-Z0-9<]", "", s)


# ---- Date parsing -------------------------------------------------------


def _parse_yymmdd(yymmdd: str, *, future: bool = False) -> str | None:
    """Parse a YYMMDD MRZ date into ISO YYYY-MM-DD.

    `future=True` for expiry dates (years 0-50 -> 20xx, 51-99 -> 19xx is
    nonsensical for an expiry, so we always expand to 20xx).
    `future=False` for DOB (we use the standard ICAO sliding window).
    """
    if not yymmdd or len(yymmdd) != 6 or not yymmdd.isdigit():
        return None

    yy, mm, dd = int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:6])

    if future:
        year = 2000 + yy
    else:
        # Two-digit year window for DOB. ICAO recommends "if greater than the
        # current year +- a small margin then 19xx else 20xx". We use the
        # simple rule: <= current year + 5 is 20xx, else 19xx.
        current_yy = date.today().year % 100
        year = 2000 + yy if yy <= current_yy + 5 else 1900 + yy

    try:
        return date(year, mm, dd).isoformat()
    except ValueError:
        return None


# ---- Detection: pull MRZ lines out of the OCR results -------------------


# A candidate MRZ line is mostly upper-case letters / digits / `<`, at least
# 25 characters long. Real MRZ lines are 30, 36 or 44 chars; we relax the
# lower bound to tolerate one or two missed characters at the edges.
_MRZ_CANDIDATE = re.compile(r"^[A-Z0-9<]{25,}$")


def _find_mrz_lines_at_threshold(
    lines: list[OcrLine], image_height: int, *, bottom_frac: float
) -> list[OcrLine]:
    """Collect MRZ-shaped lines whose centre is in the lower ``bottom_frac`` of the image."""
    threshold_y = image_height * (1.0 - bottom_frac)
    candidates: list[OcrLine] = []
    for line in lines:
        cleaned = _clean_mrz_chars(line.text)
        if not _MRZ_CANDIDATE.match(cleaned):
            continue
        if len(cleaned) < 28 or len(cleaned) > 46:
            continue
        if line.cy < threshold_y:
            continue
        candidates.append(OcrLine(text=cleaned, score=line.score, bbox=line.bbox))
    candidates.sort(key=lambda l: l.cy)
    if len(candidates) <= 3:
        return candidates
    return candidates[-3:]


def find_mrz_lines(lines: list[OcrLine], image_height: int) -> list[OcrLine]:
    """Return the OCR lines that look like MRZ lines, in top-to-bottom order.

    We first require candidates in the bottom ~35% of the image (reduces false
    positives from headings). If none are found, we retry with the bottom ~45%
    to tolerate tight crops on travel documents and phone photos.
    """
    primary = _find_mrz_lines_at_threshold(lines, image_height, bottom_frac=0.35)
    if primary:
        return primary
    return _find_mrz_lines_at_threshold(lines, image_height, bottom_frac=0.45)


def _pad_to(s: str, n: int) -> str:
    """Pad a MRZ line with `<` to its expected length, or trim if too long."""
    if len(s) > n:
        return s[:n]
    return s + "<" * (n - len(s))


# ---- Parsed result ------------------------------------------------------


@dataclass
class MrzChecks:
    """Per-field check-digit results."""

    document_number: bool | None = None
    date_of_birth: bool | None = None
    date_of_expiry: bool | None = None
    personal_number: bool | None = None
    composite: bool | None = None

    def all_passed(self) -> bool:
        # Treat None (not applicable) as a pass.
        return all(v is not False for v in vars(self).values())


@dataclass
class MrzData:
    """All fields extractable from an MRZ block."""

    format: str = ""                 # "TD1" | "TD2" | "TD3"
    raw: str = ""                    # the joined raw lines as we parsed them
    document_type: str = ""
    issuing_country: str = ""
    surname: str = ""
    given_names: str = ""
    document_number: str = ""
    nationality: str = ""
    date_of_birth: str | None = None
    sex: str = ""
    date_of_expiry: str | None = None
    personal_number: str = ""
    checks: MrzChecks = field(default_factory=MrzChecks)

    @property
    def valid(self) -> bool:
        """True when every applicable check digit passes."""
        return self.checks.all_passed()


# ---- Parsing ------------------------------------------------------------


def _split_name(field_str: str) -> tuple[str, str]:
    """Split an MRZ name field into (surname, given_names).

    Names are formatted "SURNAME<<GIVEN<NAMES<<<<<...". We strip filler `<`
    and convert remaining `<` between given names into spaces.
    """
    parts = field_str.split("<<", 1)
    surname = parts[0].replace("<", " ").strip()
    given = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
    return surname, given


def parse_td3(line1: str, line2: str) -> MrzData:
    """Parse a TD3 (passport) MRZ. Each line is exactly 44 chars."""
    line1 = _pad_to(line1, 44)
    line2 = _pad_to(line2, 44)

    document_type = line1[0]                           # P
    # line1[1] is a type variant (often '<' or 'D' for diplomatic, etc.).
    issuing_country = _country_code(line1[2:5])
    surname, given = _split_name(line1[5:44])

    # Number positions are alphanumeric in MRZ, so we don't force-digits.
    document_number_raw = line2[0:9]
    document_number = document_number_raw.replace("<", "")
    doc_check = _fix_digits(line2[9])
    nationality = _country_code(line2[10:13])
    dob_raw = _fix_digits(line2[13:19])
    dob_check = _fix_digits(line2[19])
    sex_c = line2[20]
    sex = sex_c if sex_c in ("M", "F", "X") else ""
    expiry_raw = _fix_digits(line2[21:27])
    expiry_check = _fix_digits(line2[27])
    personal_raw = line2[28:42]
    personal_check = line2[42]
    composite_check = _fix_digits(line2[43])

    checks = MrzChecks(
        document_number=str(compute_check_digit(document_number_raw)) == doc_check,
        date_of_birth=str(compute_check_digit(dob_raw)) == dob_check,
        date_of_expiry=str(compute_check_digit(expiry_raw)) == expiry_check,
        # Personal number check is "<" when unused (means "no check").
        personal_number=(
            None if personal_check == "<"
            else str(compute_check_digit(personal_raw)) == _fix_digits(personal_check)
        ),
        composite=str(
            compute_check_digit(line2[0:10] + line2[13:20] + line2[21:28] + line2[28:43])
        ) == composite_check,
    )

    return MrzData(
        format="TD3",
        raw=f"{line1}\n{line2}",
        document_type=document_type if document_type != "<" else "",
        issuing_country=issuing_country,
        surname=surname,
        given_names=given,
        document_number=document_number,
        nationality=nationality,
        date_of_birth=_parse_yymmdd(dob_raw, future=False),
        sex=sex,
        date_of_expiry=_parse_yymmdd(expiry_raw, future=True),
        personal_number=personal_raw.replace("<", ""),
        checks=checks,
    )


def parse_td2(line1: str, line2: str) -> MrzData:
    """Parse a TD2 (legacy travel doc) MRZ. Each line is 36 chars."""
    line1 = _pad_to(line1, 36)
    line2 = _pad_to(line2, 36)

    document_type = line1[0]
    issuing_country = _country_code(line1[2:5])
    surname, given = _split_name(line1[5:36])

    document_number_raw = line2[0:9]
    doc_check = _fix_digits(line2[9])
    nationality = _country_code(line2[10:13])
    dob_raw = _fix_digits(line2[13:19])
    dob_check = _fix_digits(line2[19])
    sex_c = line2[20]
    sex = sex_c if sex_c in ("M", "F", "X") else ""
    expiry_raw = _fix_digits(line2[21:27])
    expiry_check = _fix_digits(line2[27])
    personal_raw = line2[28:35]
    composite_check = _fix_digits(line2[35])

    checks = MrzChecks(
        document_number=str(compute_check_digit(document_number_raw)) == doc_check,
        date_of_birth=str(compute_check_digit(dob_raw)) == dob_check,
        date_of_expiry=str(compute_check_digit(expiry_raw)) == expiry_check,
        composite=str(
            compute_check_digit(line2[0:10] + line2[13:20] + line2[21:28] + line2[28:35])
        ) == composite_check,
    )

    return MrzData(
        format="TD2",
        raw=f"{line1}\n{line2}",
        document_type=document_type if document_type != "<" else "",
        issuing_country=issuing_country,
        surname=surname,
        given_names=given,
        document_number=document_number_raw.replace("<", ""),
        nationality=nationality,
        date_of_birth=_parse_yymmdd(dob_raw, future=False),
        sex=sex,
        date_of_expiry=_parse_yymmdd(expiry_raw, future=True),
        personal_number=personal_raw.replace("<", ""),
        checks=checks,
    )


def parse_td1(line1: str, line2: str, line3: str) -> MrzData:
    """Parse a TD1 (ID-card-style) MRZ. Each line is 30 chars."""
    line1 = _pad_to(line1, 30)
    line2 = _pad_to(line2, 30)
    line3 = _pad_to(line3, 30)

    document_type = line1[0]
    issuing_country = _country_code(line1[2:5])
    document_number_raw = line1[5:14]
    doc_check = _fix_digits(line1[14])
    optional1 = line1[15:30]

    dob_raw = _fix_digits(line2[0:6])
    dob_check = _fix_digits(line2[6])
    sex_c = line2[7]
    sex = sex_c if sex_c in ("M", "F", "X") else ""
    expiry_raw = _fix_digits(line2[8:14])
    expiry_check = _fix_digits(line2[14])
    nationality = _country_code(line2[15:18])
    optional2 = line2[18:29]
    composite_check = _fix_digits(line2[29])

    surname, given = _split_name(line3[0:30])

    checks = MrzChecks(
        document_number=str(compute_check_digit(document_number_raw)) == doc_check,
        date_of_birth=str(compute_check_digit(dob_raw)) == dob_check,
        date_of_expiry=str(compute_check_digit(expiry_raw)) == expiry_check,
        composite=str(
            compute_check_digit(
                line1[5:30] + line2[0:7] + line2[8:15] + line2[18:29]
            )
        ) == composite_check,
    )

    return MrzData(
        format="TD1",
        raw=f"{line1}\n{line2}\n{line3}",
        document_type=document_type if document_type != "<" else "",
        issuing_country=issuing_country,
        surname=surname,
        given_names=given,
        document_number=document_number_raw.replace("<", ""),
        nationality=nationality,
        date_of_birth=_parse_yymmdd(dob_raw, future=False),
        sex=sex,
        date_of_expiry=_parse_yymmdd(expiry_raw, future=True),
        personal_number=(optional1 + optional2).replace("<", ""),
        checks=checks,
    )


def parse_mrz(lines: list[str]) -> MrzData | None:
    """Parse already-extracted raw MRZ lines.

    Picks the format based on line count and length. Returns None if the
    input doesn't look like a recognised MRZ.
    """
    cleaned = [_clean_mrz_chars(l) for l in lines if l and l.strip()]
    if not cleaned:
        return None

    candidates: list[MrzData] = []

    # Try all adjacent pairs as TD3/TD2 candidates.
    for i in range(len(cleaned) - 1):
        l1, l2 = cleaned[i], cleaned[i + 1]
        if len(l1) >= 40:
            candidates.append(parse_td3(l1, l2))
        if 33 <= len(l1) <= 39:
            candidates.append(parse_td2(l1, l2))

    # Try all adjacent triples as TD1 candidates.
    for i in range(len(cleaned) - 2):
        l1, l2, l3 = cleaned[i], cleaned[i + 1], cleaned[i + 2]
        if len(l1) <= 32:
            candidates.append(parse_td1(l1, l2, l3))

    if not candidates:
        return None

    # Prefer fully valid checksum parses; otherwise pick the highest number of
    # passing checks as a fallback.
    valid = [c for c in candidates if c.valid]
    if valid:
        return valid[0]

    def _score(c: MrzData) -> int:
        values = vars(c.checks).values()
        return sum(1 for v in values if v is True)

    candidates.sort(key=_score, reverse=True)
    best = candidates[0]
    return best if _score(best) > 0 else None


def extract_mrz(ocr_lines: list[OcrLine], image_height: int) -> MrzData | None:
    """End-to-end: detect MRZ lines in OCR output and parse them."""
    candidates = find_mrz_lines(ocr_lines, image_height)
    if not candidates:
        return None
    return parse_mrz([c.text for c in candidates])
