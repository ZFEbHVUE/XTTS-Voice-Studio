"""Ordered text matching for ASR diagnostics and occurrence-specific pitch tags.

ASR differences are evidence to inspect, not proof of what a listener hears.
"""
import re
import unicodedata
from difflib import SequenceMatcher


def strip_pitch_marks(text):
    """Remove Studio pitch annotations before splitting on braces or the comment marker."""
    text = re.sub(r'\{(?=[^}]*\d)\s*(?:[A-G](?:#|b)?\d|[+-]?\d+(?:\.\d+)?(?:>[+-]?\d+(?:\.\d+)?)?)?\s*,?\s*(?:[xdb]\d+(?:\.\d+)?)?\s*\}', '', text)
    text = re.sub(r'\[p:(?:[+-]?\d+(?:\.\d+)?|\?)\]', '', text)
    text = re.sub(r'\[tempo=[\d.]+\]', '', text, flags=re.I)
    return text


def script_prose(raw):
    """Extract the words of a Studio prompt for a short search or comparison clip."""
    lines = []
    for line in (raw or '').splitlines():
        line = strip_pitch_marks(line).split('#', 1)[0].strip()
        if not line or re.match(r'^[a-zA-Z_]\w*\s*=', line):
            continue
        line = re.sub(r'\{\s*\d+\s*,[^}]*\}|\[(?:\s*\d+(?:\s*,[^\]]*)?\s*|'
                      r'pause=[^\]]*|music=[^\]]*|/?parallel[^\]]*|tempo=[^\]]*)\]', ' ', line, flags=re.I)
        if line.strip():
            lines.append(line)
    return ' '.join(' '.join(lines).split())


def spoken_text(text):
    """The exact text the Studio renderer sends to XTTS for one utterance."""
    text = strip_pitch_marks(text)
    text = re.sub(r'[.!?]+\s*$', '', text)
    return ' '.join(text.split())


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize('NFC', text).casefold(), re.UNICODE)


def ordered_matches(expected, observed):
    """Map exact matching word positions, preserving order and repeated words."""
    matcher = SequenceMatcher(None, expected, observed, autojunk=False)
    return {a + k: b + k for a, b, size in matcher.get_matching_blocks() for k in range(size)}


def ending_metrics(said, asked, tail_size=8):
    expected, observed = words(asked), words(said)
    if not expected:
        raise ValueError("Expected text must contain words")
    if tail_size < 1:
        raise ValueError("tail_size must be positive")
    matches = ordered_matches(expected, observed)
    tail_start = max(0, len(expected) - tail_size)
    kept = sum(i in matches for i in range(tail_start, len(expected)))
    missing_suffix = len(expected) - 1 - max(matches, default=-1)
    return dict(tail_kept=kept / (len(expected) - tail_start),
                missing_suffix=missing_suffix, word_ratio=len(observed) / len(expected),
                matched_fraction=len(matches) / len(expected),
                suspect=missing_suffix >= 2 or kept / (len(expected) - tail_start) < .75)
