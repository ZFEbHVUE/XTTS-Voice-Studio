"""Who speaks, and keep one voice: whole phrases chosen by voice identity (3.11.0).

``extract_voices.py --speakers`` finds the voices of a recording from speaker
embeddings (ECAPA) of 2 s windows and writes a short sample of each, so the
voice to keep is chosen by ear rather than by a pitch threshold. The windows
are cut in two while the two sides differ clearly (see cluster), so one speaker
stays one voice and the number of voices needs no setting. ``--speaker N`` then
keeps that voice:

* a phrase is speech between two pauses; runs longer than MAX_PHRASE_S are cut
  at their quietest point. A phrase is kept whole or not at all, so no word is
  cut in two;
* it is kept when it is nearest to the chosen voice, when none of its 1 s
  windows sounds clearly like another voice, and when its score clears a
  threshold calibrated on the recording itself;
* mixed or uncertain phrases go to _review.wav; other voices are dropped.

This routes phrases. It does not unmix two voices speaking at the same time.
"""
import json
import math
import os
import re

import numpy as np

from voice_routing import Region

PROFILE_VERSION = 1
ENCODER_NAME = 'speechbrain/spkrec-ecapa-voxceleb'
MIN_IDENTIFY_S = 1.0     # shorter phrases carry too little audio for an embedding
MAX_PHRASE_S = 8.0       # longer speech runs are cut at their quietest point
WINDOW_S = 1.0           # windows that look for a change of voice inside a phrase
WINDOW_STEP_S = .25
WINDOW_MARGIN = .05      # a window must prefer another voice by this much
DISCOVERY_WINDOW_S = 2.0  # windows on which the voices are found
DISCOVERY_STEP_S = 1.0
MAX_VOICES = 8
MIN_SEPARATION = .12     # within-voice minus between-voice cosine for a cut
MINOR_S = 3.0            # voices with less speech than this are listed as minor
SAMPLE_S = 10.0          # length of the listening sample of each voice
SCORE_FLOOR = .25        # no phrase below this cosine is ever kept


def unit(vector):
    vector = np.asarray(vector, dtype=float).ravel()
    norm = np.linalg.norm(vector)
    if not vector.size or not np.isfinite(vector).all() or norm < 1e-12:
        raise ValueError('Invalid speaker embedding')
    return vector / norm


def _chunk(y, sr, start, end):
    return y[max(0, int(round(start * sr))):min(len(y), int(round(end * sr)))]


def _audible(chunk):
    return chunk.size > 0 and float(np.sqrt(np.mean(chunk.astype(float) ** 2))) >= 1e-5


# ── phrases ──────────────────────────────────────────────────────────────────

def split_long_phrases(y, sr, phrases, max_len=MAX_PHRASE_S, edge=1.0):
    """Cut speech runs longer than max_len at their quietest 20 ms, recursively.

    The cut never falls within `edge` seconds of either end, so no piece is a
    sliver. Returns the phrases in time order.
    """
    if not (max_len > 2 * edge > 0):
        raise ValueError('max_len must exceed twice the edge')
    hop = max(1, round(.01 * sr))
    frame = max(hop, round(.02 * sr))
    out, stack = [], [(float(a), float(b)) for a, b in reversed(list(phrases))]
    while stack:
        start, end = stack.pop()
        if end - start <= max_len:
            out.append((start, end))
            continue
        lo, hi = int((start + edge) * sr), int((end - edge) * sr)
        seg = y[lo:hi].astype(float)
        if len(seg) < 2 * frame:
            out.append((start, end))
            continue
        energy = np.concatenate([[0.], np.cumsum(seg ** 2)])
        index = np.arange(0, len(seg) - frame + 1, hop)
        quietest = index[int(np.argmin(energy[index + frame] - energy[index]))]
        cut = (lo + quietest + frame // 2) / sr
        stack.append((cut, end))
        stack.append((start, cut))
    return out


def phrase_embeddings(y, sr, phrases, encoder, minimum=MIN_IDENTIFY_S):
    """{phrase index: unit embedding} for the phrases long enough to identify."""
    out = {}
    for index, (start, end) in enumerate(phrases):
        if end - start < minimum:
            continue
        chunk = _chunk(y, sr, start, end)
        if _audible(chunk):
            out[index] = unit(encoder.embed(chunk, sr=sr))
    return out


# ── who speaks ───────────────────────────────────────────────────────────────

def speech_windows(phrases, window=DISCOVERY_WINDOW_S, step=DISCOVERY_STEP_S,
                   minimum=MIN_IDENTIFY_S):
    """(phrase index, start, end) windows inside the phrases.

    Voices are found on windows, not on phrases: in a quick exchange a phrase
    often holds both speakers, and its embedding is then neither of them.
    """
    out = []
    for index, (start, end) in enumerate(phrases):
        length = end - start
        if length < minimum:
            continue
        if length <= window:
            out.append((index, start, end))
            continue
        count = 1 + math.ceil((length - window) / step)
        for left in np.linspace(start, end - window, count):
            out.append((index, float(left), float(left) + window))
    return out


def split_separation(E, phrase_ids, labels):
    """Mean cosine within the two sides minus mean cosine across them.

    Only pairs from different phrases count: two windows of one phrase share
    words and overlap in time, so they look alike whoever speaks. None when a
    side offers nothing to compare.
    """
    sims = E @ E.T
    upper = np.triu_indices(len(E), 1)
    same_side = labels[upper[0]] == labels[upper[1]]
    other_phrase = phrase_ids[upper[0]] != phrase_ids[upper[1]]
    values = sims[upper]
    within, between = values[same_side & other_phrase], values[~same_side & other_phrase]
    if not within.size:
        within = values[same_side]
    if not within.size or not between.size:
        return None
    return float(within.mean() - between.mean())


def cluster(embeddings, phrase_ids, max_voices=MAX_VOICES, separation=MIN_SEPARATION):
    """Split the windows in two while the two sides are clearly different voices.

    Each group is cut by 2-means; the cut is kept when split_separation reaches
    `separation` and both sides hold two windows or more, then each side is
    tried again. One speaker stays one voice, because his phrases resemble each
    other as much across a cut as within it. Returns (labels from 0, list of
    the separations of the cuts kept).
    """
    E = np.stack(embeddings)
    phrase_ids = np.asarray(phrase_ids)
    from sklearn.cluster import KMeans
    pending, final, kept = [np.arange(len(E))], [], []
    while pending:
        group = pending.pop(0)
        if len(group) < 4 or len(final) + len(pending) + 1 >= max_voices:
            final.append(group)
            continue
        sides = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(E[group])
        quality = (split_separation(E[group], phrase_ids[group], sides)
                   if np.bincount(sides, minlength=2).min() >= 2 else None)
        if quality is None or quality < separation:
            final.append(group)
            continue
        kept.append(quality)
        pending += [group[sides == 0], group[sides == 1]]
    labels = np.empty(len(E), dtype=int)
    for label, group in enumerate(final):
        labels[group] = label
    return labels, kept


def _union_seconds(intervals):
    total, current = 0., None
    for start, end in sorted(intervals):
        if current and start <= current[1]:
            current[1] = max(current[1], end)
            continue
        if current:
            total += current[1] - current[0]
        current = [start, end]
    return total + (current[1] - current[0] if current else 0.)


def _is_minor(voice):
    return voice['seconds'] < MINOR_S or voice['windows'] < 2


def sample_intervals(candidates, target=SAMPLE_S):
    """Pick (start, end, score, whole_phrase) candidates for a listening sample.

    Whole phrases of the voice come first, best scores first, then windows; no
    two picks overlap. Returned in time order.
    """
    chosen, total = [], 0.
    for start, end, _, _ in sorted(candidates, key=lambda c: (c[3], c[2]), reverse=True):
        if any(start < b and a < end for a, b in chosen):
            continue
        chosen.append((start, end))
        total += end - start
        if total >= target:
            break
    return sorted(chosen)


def sample_audio(y, sr, intervals, gap=.3, fade_ms=5.):
    parts = []
    for start, end in intervals:
        chunk = _chunk(y, sr, start, end).astype(np.float32).copy()
        fade = min(round(fade_ms * sr / 1000), len(chunk) // 4)
        if fade > 1:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            chunk[:fade] *= ramp
            chunk[-fade:] *= ramp[::-1]
        if parts:
            parts.append(np.zeros(round(gap * sr), dtype=np.float32))
        parts.append(chunk)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def median_f0(estimate, audio, sr):
    try:
        f0, voiced, _, _ = estimate(audio, sr)
    except Exception:
        return None
    f0 = np.asarray(f0, dtype=float)
    values = f0[np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (f0 > 0)]
    return float(np.median(values)) if values.size >= 3 else None


def discover(y, sr, phrases, encoder, estimate=None, max_voices=MAX_VOICES,
             separation=MIN_SEPARATION):
    """The voices of a recording, the one with the most speech first.

    Returns (voices, separations of the cuts). Each voice: number, seconds (speech covered
    by its windows), windows, phrases (phrases whose windows are all its own),
    centroid, self_score (median cosine of its windows to the centroid), minor,
    sample (intervals of its listening sample), median_f0 (Hz, or None).
    """
    windows = []
    for index, start, end in speech_windows(phrases):
        chunk = _chunk(y, sr, start, end)
        if _audible(chunk):
            windows.append((index, start, end, unit(encoder.embed(chunk, sr=sr))))
    if not windows:
        return [], []
    labels, cuts = cluster([w[3] for w in windows], [w[0] for w in windows], max_voices, separation)
    voices = []
    for label in sorted(set(labels)):
        members = [w for w, l in zip(windows, labels) if l == label]
        centroid = unit(np.mean([w[3] for w in members], axis=0))
        scores = [float(w[3] @ centroid) for w in members]
        voices.append(dict(members=members, scores=scores, centroid=centroid,
                           windows=len(members),
                           seconds=_union_seconds([(w[1], w[2]) for w in members])))
    owner = {}
    for voice in voices:
        for w in voice['members']:
            owner.setdefault(w[0], set()).add(id(voice))
    voices.sort(key=lambda v: (-v['seconds'], v['members'][0][1]))
    for number, voice in enumerate(voices, 1):
        voice['number'] = number
        voice['minor'] = _is_minor(voice)
        voice['self_score'] = float(np.median(voice['scores']))
        mine = {w[0] for w in voice['members']}
        whole = [i for i in sorted(mine) if owner[i] == {id(voice)}]
        voice['phrases'] = len(whole)
        candidates = []
        for i in whole:
            phrase_scores = [s for w, s in zip(voice['members'], voice['scores']) if w[0] == i]
            candidates.append((phrases[i][0], phrases[i][1], float(np.mean(phrase_scores)), True))
        candidates += [(w[1], w[2], s, False) for w, s in zip(voice['members'], voice['scores'])]
        voice['sample'] = sample_intervals(candidates)
        voice['median_f0'] = (median_f0(estimate, sample_audio(y, sr, voice['sample']), sr)
                              if estimate else None)
    return voices, cuts


# ── profile (speakers.json) ──────────────────────────────────────────────────

def source_identity(path):
    status = os.stat(path)
    return dict(path=os.path.realpath(path), size=int(status.st_size),
                mtime=round(float(status.st_mtime), 3))


def sample_name(number):
    """The listening sample of a voice. "_listen" because it is about 10 s,
    too short to clone from (3.11.1; speaker_N.wav before)."""
    return f'speaker_{int(number)}_listen.wav'


def write_profile(path, source, settings, voices, cuts=()):
    body = dict(
        version=PROFILE_VERSION, encoder=ENCODER_NAME, source=source_identity(source),
        settings=settings,
        separations=[round(float(c), 4) for c in cuts],
        speakers=[dict(number=v['number'], seconds=round(v['seconds'], 2),
                       phrases=v['phrases'], windows=v['windows'],
                       median_f0=None if v['median_f0'] is None else round(v['median_f0'], 1),
                       self_score=round(v['self_score'], 4), minor=bool(v['minor']),
                       sample=sample_name(v['number']),
                       centroid=[float(x) for x in v['centroid']])
                  for v in voices])
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(body, handle, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(temporary, path)
    return body


def load_profile(path):
    """The profile, with `centroids` {number: unit vector} added."""
    with open(path, encoding='utf-8') as handle:
        body = json.load(handle)
    if body.get('version') != PROFILE_VERSION:
        raise ValueError(f'{path}: unknown speakers.json version {body.get("version")!r}; '
                         'run Who speaks? again')
    speakers = body.get('speakers') or []
    if not speakers:
        raise ValueError(f'{path}: no voice in this profile')
    centroids = {}
    for speaker in speakers:
        number = speaker.get('number')
        if not isinstance(number, int) or number < 1 or number in centroids:
            raise ValueError(f'{path}: invalid or repeated voice number {number!r}')
        centroids[number] = unit(speaker.get('centroid') or [])
    if len({len(c) for c in centroids.values()}) != 1:
        raise ValueError(f'{path}: voices of different embedding sizes')
    body['centroids'] = centroids
    return body


def parse_speaker_numbers(text):
    """'2', '1,3', '1 3' -> sorted unique voice numbers."""
    text = str(text).strip()
    if not re.fullmatch(r'\d+(\s*[,; ]\s*\d+)*', text):
        raise ValueError(f'Voice numbers expected, like 2 or 1,3: {text!r}')
    numbers = sorted({int(n) for n in re.findall(r'\d+', text)})
    if 0 in numbers:
        raise ValueError('Voices are numbered from 1')
    return numbers


def source_changes(profile, source, settings):
    """What differs between the analysed recording and this one (texts)."""
    notes = []
    recorded = profile.get('source') or {}
    current = source_identity(source)
    if recorded.get('path') != current['path']:
        notes.append(f"the voices were measured on {recorded.get('path')}: "
                     'voice numbers refer to that recording')
    elif (recorded.get('size'), recorded.get('mtime')) != (current['size'], current['mtime']):
        notes.append('the source changed since Who speaks? ran')
    for key, value in settings.items():
        if (profile.get('settings') or {}).get(key, value) != value:
            notes.append(f"{key} was {profile['settings'][key]!r} for Who speaks?, now {value!r}")
    return notes


# ── keep one voice ───────────────────────────────────────────────────────────

def calibrate(positives, negatives, floor=SCORE_FLOOR):
    """A threshold between the chosen voice and the others, on this recording.

    positives: scores (to the chosen voice) of phrases nearest to it;
    negatives: scores of phrases nearest to another voice. With a gap, the
    threshold sits midway between the 10th percentile of the first and the
    90th of the second; when they overlap, at the 90th of the others, so that
    doubt goes to review rather than into the output.
    """
    pos = np.asarray(positives, dtype=float)
    neg = np.asarray(negatives, dtype=float)
    info = dict(positives=int(pos.size), negatives=int(neg.size))
    if not pos.size:
        return dict(info, threshold=None, rule='no phrase is nearest to the chosen voice')
    p10 = float(np.percentile(pos, 10))
    info['chosen_p10'] = p10
    if neg.size:
        n90 = float(np.percentile(neg, 90))
        info['others_p90'] = n90
        if p10 > n90:
            threshold = (p10 + n90) / 2
            rule = 'midway between the chosen voice (10th percentile) and the others (90th)'
        else:
            threshold = n90
            rule = ('the voices overlap: threshold at the 90th percentile of the others, '
                    'more of the chosen voice goes to review')
    else:
        median = float(np.median(pos))
        spread = 1.4826 * float(np.median(np.abs(pos - median)))
        threshold = median - 3 * spread
        rule = 'one voice only: its outlying phrases go to review'
    if threshold < floor:
        threshold, rule = floor, rule + f' (raised to the floor {floor})'
    return dict(info, threshold=float(threshold), rule=rule)


def _window_prefers_other(y, sr, start, end, encoder, centroids, targets):
    """True when a 1 s window of the phrase sounds clearly like another voice."""
    others = [n for n in centroids if n not in targets]
    if not others or end - start < WINDOW_S + WINDOW_STEP_S:
        return False
    count = 1 + math.ceil((end - start - WINDOW_S) / WINDOW_STEP_S)
    for left in np.linspace(start, end - WINDOW_S, count):
        chunk = _chunk(y, sr, left, left + WINDOW_S)
        if not _audible(chunk):
            continue
        e = unit(encoder.embed(chunk, sr=sr))
        best_target = max(float(e @ centroids[n]) for n in targets)
        best_other = max(float(e @ centroids[n]) for n in others)
        if best_other - best_target > WINDOW_MARGIN:
            return True
    return False


def select_phrases(y, sr, phrases, encoder, centroids, targets, margin=.08):
    """Label every phrase target / other / unknown; returns (regions, calibration)."""
    targets = set(targets)
    missing = targets - set(centroids)
    if missing:
        raise ValueError(f'No voice {sorted(missing)} in the profile '
                         f'(voices: {sorted(centroids)})')
    embeddings = phrase_embeddings(y, sr, phrases, encoder)
    facts = []
    for index, (start, end) in enumerate(phrases):
        if index not in embeddings:
            facts.append(None)
            continue
        scores = {n: float(embeddings[index] @ c) for n, c in centroids.items()}
        nearest = max(scores, key=scores.get)
        best_target = max(scores[n] for n in targets)
        others = [scores[n] for n in scores if n not in targets]
        mixed = (nearest in targets
                 and _window_prefers_other(y, sr, start, end, encoder, centroids, targets))
        facts.append(dict(nearest=nearest, score=best_target,
                          other=max(others) if others else None, mixed=mixed))
    calibration = calibrate(
        [f['score'] for f in facts if f and f['nearest'] in targets and not f['mixed']],
        [f['score'] for f in facts if f and f['nearest'] not in targets])
    threshold = calibration['threshold']
    regions = []
    for (start, end), fact in zip(phrases, facts):
        if fact is None:
            regions.append(Region(start, end, 'unknown', 'too_short_to_identify'))
            continue
        speaker = f"speaker_{fact['nearest']}"
        if fact['nearest'] not in targets:
            label, reason = 'other', 'another_voice'
        elif fact['mixed']:
            label, reason = 'unknown', 'voice_change_inside_phrase'
        elif threshold is None or fact['score'] < threshold:
            label, reason = 'unknown', 'below_calibrated_threshold'
        elif fact['other'] is not None and fact['score'] - fact['other'] < margin:
            label, reason = 'unknown', 'ambiguous_between_voices'
        else:
            label, reason = 'target', 'voice_match'
        regions.append(Region(start, end, label, reason, round(fact['score'], 4), speaker))
    return regions, calibration
