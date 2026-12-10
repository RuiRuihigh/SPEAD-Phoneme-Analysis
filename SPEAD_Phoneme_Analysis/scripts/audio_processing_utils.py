"""Text normalization, word alignment, reading grouping, and TextGrid validation."""
from __future__ import annotations

import math
import re
from pathlib import Path

from num2words import num2words
from rapidfuzz.distance import Levenshtein


NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?%?(?!\w)", re.I)


def expand_numbers(text: str) -> str:
    def expand(match):
        value = match.group().replace(",", "")
        percent = value.endswith("%")
        value = value.rstrip("%")
        ordinal = bool(re.search(r"(?:st|nd|rd|th)$", value, re.I))
        if ordinal:
            value = value[:-2]
        sign = "minus " if value.startswith("-") else "plus " if value.startswith("+") else ""
        value = value.lstrip("+-")
        whole, dot, fraction = value.partition(".")
        if len(whole) > 1 and whole.startswith("0") and not ordinal:
            words = " ".join(num2words(int(d)) for d in whole)
        else:
            words = num2words(int(whole), to="ordinal" if ordinal else "cardinal")
        if dot:
            words += " point " + " ".join(num2words(int(d)) for d in fraction)
        return sign + words + (" percent" if percent else "")
    return NUMBER.sub(expand, text)


def word_opcodes(ref, hyp):
    """Minimum-cost, unit-weight word edits, including repeated words."""
    return Levenshtein.opcodes(ref, hyp)


def df_reading_groups(items, reference):
    """Only join numbered parts with strong, ordered reference evidence.

    Main recordings remain independent. Extras and ambiguous parts are retained
    as diagnostic rows, never silently appended to a full reading.
    """
    groups = []
    parts = []
    for item in items:
        tag = item["variant_tag"].lower()
        if tag == "main":
            groups.append(([item], "single_reading", True))
        elif tag.isdigit():
            parts.append(item)
        else:
            groups.append(([item], "unverified_variant", False))
    parts.sort(key=lambda it: int(it["variant_tag"]))
    spans = []
    for item in parts:
        hyp = item["hyp_tokens"]
        # Isolated common words can align outside the actual passage. Require
        # consecutive three-word anchors rather than treating those as bounds.
        matches = [i for tag, i1, i2, _, _ in word_opcodes(reference, hyp)
                   if tag == "equal" and i2 - i1 >= 3 for i in range(i1, i2)]
        spans.append((min(matches), max(matches) + 1, len(matches)) if matches else (0, 0, 0))
    numbered = [int(it["variant_tag"]) for it in parts]
    verified = (
        len(parts) >= 2 and numbered == list(range(1, len(parts) + 1))
        and all(n >= 20 and n / max(len(it["hyp_tokens"]), 1) >= .8
                and n / max(end - start, 1) >= .8
                for it, (start, end, n) in zip(parts, spans))
        and all(0 <= right[0] - left[1] <= 10 for left, right in zip(spans, spans[1:]))
        and spans[0][0] <= 10 and len(reference) - spans[-1][1] <= 10
        and sum(n for _, _, n in spans) / max(len(reference), 1) >= .8
    )
    if verified:
        groups.append((parts, "verified_split_reading", True))
    else:
        groups.extend(([it], "unverified_split_part", False) for it in parts)
    return groups


def inspect_textgrid(path: Path, expected_duration: float | None = None) -> dict:
    """Validate MFA long TextGrids before counting successful alignments."""
    if not path.exists():
        return {"status": "missing", "phones": [], "duration": 0.0}
    text = path.read_text(encoding="utf-8")
    tiers = re.split(r"(?m)^\s*item \[\d+\]:\s*$", text)
    tier = next((t for t in tiers[1:] if re.search(r'name\s*=\s*"phones"', t)), None)
    if tier is None:
        return {"status": "missing_phone_tier", "phones": [], "duration": 0.0}
    header = tier.split("intervals [", 1)[0]
    bounds = re.findall(r"\b(xmin|xmax)\s*=\s*([^\s]+)", header)
    try:
        bounds = {k: float(v) for k, v in bounds}
        lo, hi = bounds["xmin"], bounds["xmax"]
        if not all(map(math.isfinite, (lo, hi))) or lo < 0 or hi <= lo:
            raise ValueError("invalid tier bounds")
        if expected_duration is not None and abs(hi - expected_duration) > .02:
            raise ValueError("duration mismatch")
        declared = int(re.search(r"intervals:\s*size\s*=\s*(\d+)", header).group(1))
        blocks = re.split(r"intervals \[\d+\]:", tier)[1:]
        if len(blocks) != declared:
            raise ValueError("interval count mismatch")
        phones, duration, previous = [], 0.0, lo
        for block in blocks:
            start = float(re.search(r"xmin\s*=\s*([^\s]+)", block).group(1))
            end = float(re.search(r"xmax\s*=\s*([^\s]+)", block).group(1))
            label = re.search(r'text\s*=\s*"((?:[^"]|"")*)"', block).group(1).strip()
            if (not all(map(math.isfinite, (start, end))) or start < lo - 1e-6
                    or end > hi + 1e-6 or end <= start or start < previous - 1e-6):
                raise ValueError("invalid interval bounds")
            previous = end
            if label not in {"", "sil", "sp"}:
                phones.append(re.sub(r"[012]$", "", label))
                duration += end - start
        return {"status": "aligned" if phones else "empty_phone_tier", "phones": phones, "duration": duration}
    except (ValueError, KeyError, AttributeError):
        return {"status": "invalid_intervals", "phones": [], "duration": 0.0}
