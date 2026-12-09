"""Reject XTTS takes that babble: too long for their words, or holding a long
loud stretch with no pitch (the guttural breath XTTS sometimes emits)."""
import re

import numpy as np

# Margins measured on a Camille_Sophro render (3.11.5): the six faulty sentences
# held 2.0 to 2.6 s of pitchless noise or ran 4+ s too long; clean ones held < 0.4 s.
NOISE_MIN_S = 0.7          # pitchless loud run that counts as babble
SLOW_WPS = 2.3             # slowest plausible speech at speed 1.0, words per second
SLACK_S = 1.5


def _frames(x, sr, win=0.04, hop=0.01):
    w, h = int(win * sr), int(hop * sr)
    n = 1 + max(0, (len(x) - w) // h)
    idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
    return x[idx] * np.hanning(w)[None, :], h


def pitchless_run(x, sr):
    """Longest run (s) of loud frames without a clear period between 70 and 450 Hz."""
    if len(x) < int(0.05 * sr):
        return 0.0
    f, h = _frames(x, sr)
    energy = np.sqrt(np.mean(f ** 2, axis=1)) + 1e-12
    loud = (20 * np.log10(energy / energy.max()) > -30) & (energy > 1e-4)   # 1e-4: -80 dBFS
    spec = np.fft.rfft(f, n=2 * f.shape[1], axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :f.shape[1]]
    ac /= ac[:, :1] + 1e-12
    lo, hi = int(sr / 450), int(sr / 70)
    period = ac[:, lo:hi].max(axis=1)
    k = 9                                   # 90 ms median: a stray periodic frame does not end a run
    pad = np.pad(period, k // 2, mode='edge')
    period = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)
    bad = loud & (period < 0.6)
    best = run = 0
    for b in bad:
        run = run + 1 if b else 0
        best = max(best, run)
    return best * h / sr


def speech_span(x, sr):
    if len(x) < int(0.05 * sr):
        return len(x) / sr
    f, h = _frames(x, sr)
    e = 20 * np.log10(np.sqrt(np.mean(f ** 2, axis=1)) + 1e-12)
    on = np.where((e > e.max() - 40) & (e > -80))[0]
    return 0.0 if not len(on) else (on[-1] - on[0] + 1) * h / sr


def suspect(x, sr, text, speed=1.0):
    """Reason the take looks broken, or None."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    words = len(re.findall(r"[\w'’-]+", text))
    noise = pitchless_run(x, sr)
    if noise >= NOISE_MIN_S:
        return f'{noise:.1f} s of pitchless noise'
    span, limit = speech_span(x, sr), words / (SLOW_WPS * max(speed, .3)) + SLACK_S
    if words and span > limit:
        return f'{span:.1f} s for {words} words (limit {limit:.1f} s)'
    return None


def segment_samples(audio):
    """pydub AudioSegment -> (mono float array, sample rate)."""
    x = np.array(audio.get_array_of_samples(), dtype=np.float64)
    if audio.channels > 1:
        x = x.reshape(-1, audio.channels).mean(axis=1)
    return x / float(1 << (8 * audio.sample_width - 1)), audio.frame_rate


def _badness(x, sr, text, speed):
    words = len(re.findall(r"[\w'’-]+", text))
    over = max(0.0, speech_span(x, sr) - (words / (SLOW_WPS * max(speed, .3)) + SLACK_S))
    return pitchless_run(x, sr) + over


def guarded(render, text, speed, seed, retries=3, log=print, rng=None):
    """Render; while the take looks broken, render again with another seed (up to
    `retries` times). Returns the first clean take, else the least broken one."""
    if retries <= 0:
        return render(seed)
    rng = rng or np.random.default_rng()
    draw = seed
    takes = []
    for attempt in range(retries + 1):
        audio = render(draw)
        x, sr = segment_samples(audio)
        reason = suspect(x, sr, text, speed)
        if reason is None:
            if attempt:
                log(f'[Take guard] seed {draw} is clean, kept.')
            return audio
        takes.append((_badness(x, sr, text, speed), attempt, audio))
        nxt = int(rng.integers(0, 2**31)) if seed is None else (seed + 1000 * (attempt + 1)) % (2**32)
        if attempt < retries:
            log(f'[Take guard] seed {draw}: {reason}. Retrying with seed {nxt}: "{text[:50]}"')
        draw = nxt
    best = min(takes, key=lambda t: (t[0], t[1]))
    log(f'[Take guard] no clean take after {retries + 1} tries; kept the least broken one. '
        f'Shorten or split this sentence: "{text[:60]}"')
    return best[2]
