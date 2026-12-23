"""Tokenizer for keyword search. Keeps numbers intact: '1,577' and '$1.6' must be searchable."""
import re

STOP = set("""a an and are as at be by for from has have in is it its of on or that the this to was were will with
what which who how when where did does do per than then their there these those into over under about""".split())

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3})")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    text = _THOUSANDS.sub("", text.lower())
    return [t for t in _TOKEN.findall(text) if t not in STOP]
