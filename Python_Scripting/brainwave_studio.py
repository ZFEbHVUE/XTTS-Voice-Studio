"""
brainwave_studio.py - Standalone GUI: binaural / isochronic / monaural
tones + Tibetan bowl, band & chakra presets (3 tuning systems),
multi-segment SESSION mode, pink/white/brown noise, DRONE masking.

Single file: engine + Tkinter interface.

Dependencies: numpy (required), pygame (optional: audio preview).

Run: python brainwave_studio.py
"""

import ast
import math
import os
import wave
import shutil
import tempfile
import threading
import subprocess
import queue
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext, simpledialog

try:
    import pygame
    _HAS_PYGAME = True
except Exception:
    _HAS_PYGAME = False


# Where bowls and sessions live by default: next to Python_Scripting/, the same
# way voice presets have their own folder. Created on first use, so a fresh clone
# needs nothing. The dialogs only START there -- any other folder still works.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOWL_DIR = os.path.join(_REPO_ROOT, "Brainwave_Presets", "Bowls")
SESSION_DIR = os.path.join(_REPO_ROOT, "Brainwave_Presets", "Sessions")
MUSIC_DIR = os.path.join(_REPO_ROOT, "Brainwave_Presets", "Music")
# Rendered audio goes where the voice pipeline looks for background beds, in
# the SAME copy of the repository as the running script. Without an explicit
# folder the dialog opened in the process's working directory -- so a script
# started from ~/XTTS-Voice-Studio-Testing could save into ~/XTTS-Voice-Studio.
AUDIO_OUT_DIR = os.path.join(_REPO_ROOT, "Ambient_Musics")


def preset_dir(path):
    """Return path, creating it if needed; fall back to the home folder."""
    try:
        os.makedirs(path, exist_ok=True)
        return path
    except OSError:
        return os.path.expanduser("~")


def music_to_portable(path):
    """How a music path is written into a .seg.

    A file inside Brainwave_Presets/Music is written RELATIVE to that folder,
    so the session opens on every machine where the repo is cloned, whatever
    the user name in /home. Anything else stays absolute, as before.
    """
    if not path:
        return path
    if not os.path.isabs(os.path.expanduser(str(path))):
        return str(path)                          # already relative: keep it
    p = os.path.abspath(os.path.expanduser(str(path)))
    # Inside Brainwave_Presets/Music: relative to it ("Global/bed.flac").
    # Elsewhere in the repository (Ambient_Musics/, Punctual_sounds/ used by
    # the voice pipeline): relative to the repository root
    # ("Ambient_Musics/bed.mp3"). Anything outside the repository: absolute.
    for base in (MUSIC_DIR, _REPO_ROOT):
        try:
            rel = os.path.relpath(p, base)
        except ValueError:                       # other drive on Windows
            continue
        if not rel.startswith(".."):
            return rel
    return str(path)


def resolve_music(path, base_dir=None):
    """Find the file a .seg refers to, most specific place first:
    the path as written, then relative to Brainwave_Presets/Music, then to the
    repository root, then next to the .seg itself, then by file name alone in
    the Music folder and in Ambient_Musics/ -- which rescues a session saved
    with an absolute path on another machine."""
    if not path:
        return path
    p = os.path.expanduser(str(path))
    cands = [p] if os.path.isabs(p) else []
    cands.append(os.path.join(MUSIC_DIR, p))
    cands.append(os.path.join(_REPO_ROOT, p))       # e.g. Ambient_Musics/...
    if base_dir:
        cands.append(os.path.join(base_dir, p))
    cands.append(os.path.join(MUSIC_DIR, os.path.basename(p)))
    cands.append(os.path.join(_REPO_ROOT, "Ambient_Musics", os.path.basename(p)))
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return p                                     # not found: left as written


def parse_global_music(text):
    """Read the optional 'global_music = {...}' line of a .seg, or None."""
    try:
        tree = ast.parse(text or "")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "global_music"
                for t in node.targets):
            try:
                val = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                return None
            if isinstance(val, dict) and val.get("music"):
                result = {"music": str(val["music"]),
                          "music_level": float(val.get("music_level", 0.25))}
                scope = val.get("scope", "session" if "session_envelope" in val else "segments")
                if scope not in ("segments", "session"):
                    raise ValueError("Global music scope must be 'segments' or 'session'")
                if "session_envelope" in val:
                    result.update(scope=scope, session_envelope=checked_envelope(val["session_envelope"]))
                elif scope == "session":
                    raise ValueError("Global music scope 'session' requires a session_envelope")
                return result
    return None


# Crossfade between segments and fade at both ends of the render, in seconds.
# They were fixed in the GUI (2 s and 3 s); a .seg can now carry its own.
SESSION_DEFAULTS = {"crossfade": 2.0, "fade": 3.0}


def parse_session_options(text):
    """Read the optional 'session = {"crossfade": 0, "fade": 0.5}' line of a
    .seg. Returns only the keys found, as nonnegative floats."""
    try:
        tree = ast.parse(text or "")
    except SyntaxError:
        return {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "session" for t in node.targets):
            try:
                val = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                return {}
            if not isinstance(val, dict):
                return {}
            out = {}
            for k in SESSION_DEFAULTS:
                if k in val:
                    v = float(val[k])
                    if not np.isfinite(v) or v < 0:
                        raise ValueError(f"session {k} must be a nonnegative number of seconds")
                    out[k] = v
            return out
    return {}


# ── Level shapes (3.11.2) ────────────────────────────────────────────────────
# A level may move during its segment: a second value, and the shape that
# leads from one to the other. Beat level, the segment's own music and the
# global music under the segment each have their own pair. Without a second
# value the level stays constant, as it always did.
#
#   ramp       first -> second, a straight line in dB
#   triangle   second -> first at mid-segment -> second
#   gaussian   the same, bell-shaped (sigma = 1/6 of the segment)
#   high-pass  second, rising to first by mid-segment, then held there
#   low-pass   first, held to mid-segment, then down to second
#
# High- and low-pass are drawn like the Bode plot of a first-order filter with
# time standing for log-frequency: a flat part, a knee at mid-segment, a
# straight slope in dB. The curves are computed in dB, so a ramp sounds even.
TRAPEZOIDS = ("trapezoid", "trapezoid smooth")
# Durations are percentages of each segment, not extra level controls.
DEFAULT_TIMING = "20/60/20"
TRAPEZOID_TIMINGS = {f"{a}/{h}/{r}": (a, h, r) for a, h, r in (
    (20, 60, 20), (1, 98, 1), (5, 90, 5), (10, 80, 10), (15, 70, 15),
    (25, 50, 25), (30, 40, 30), (40, 20, 40), (5, 75, 20), (20, 75, 5),
    (10, 70, 20), (20, 70, 10), (10, 60, 30), (30, 60, 10),
    (10, 50, 40), (40, 50, 10))}
LEVEL_SHAPES = ("ramp", "triangle", "gaussian", "high-pass", "low-pass", *TRAPEZOIDS)
LEVEL_SHAPE_ABBR = {"ramp": "ramp", "triangle": "tri", "gaussian": "gauss",
                    "high-pass": "hp", "low-pass": "lp",
                    "trapezoid": "trap", "trapezoid smooth": "trap~"}
# (first value, second value, shape) keys of each level in a segment
LEVEL_KEYS = {"tone": ("tone_level", "tone_level2", "tone_shape"),
              "music": ("music_level", "music_level2", "music_shape"),
              "global": ("global_level", "global_level2", "global_shape")}
_LEVEL_FLOOR = 1e-6          # -120 dB: what a level of 0 becomes in a dB curve
_GAUSS_SIGMA = 1.0 / 6.0
_BODE_SLOPE = 12.0           # sharpness of the high-/low-pass knee


def _trapezoid_phases(timing):
    fields = timing.split("/") if isinstance(timing, str) else []
    if len(fields) == 3 and all(s.strip().isascii() and s.strip().isdigit()
                                and len(s.strip()) <= 3 for s in fields):
        a, h, r = map(int, fields)
        if a > 0 and r > 0 and a + h + r == 100:
            return a, h, r
    raise ValueError("Trapezoid timing: enter attack/hold/release as whole percentages "
                     "totalling 100, with positive attack and release (e.g. 7/78/15).")


def checked_envelope(raw):
    """Canonical representation of the global bed's optional session envelope."""
    if not isinstance(raw, dict):
        raise ValueError("session_envelope must be a dictionary")

    def number(key, positive=False):
        try:
            v = float(raw[key])
            if math.isfinite(v) and (v > 0 if positive else v >= 0):
                return v
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        raise ValueError(f"Session envelope: {key} must be a finite "
                         + ("positive" if positive else "nonnegative") + " number")

    out = {"level": number("level")}
    if raw.get("level2") is None:
        return out
    sh = raw.get("shape", "ramp")
    if sh not in LEVEL_SHAPES:
        raise ValueError(f"Unknown session envelope shape: {sh!r}")
    allowed = {"level", "level2", "shape"} | ({"timing", "attack_s", "release_s"}
              if sh in TRAPEZOIDS else {"span_s", "anchor"})
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unsupported field for {sh}: {', '.join(map(str, unknown))}")
    if "anchor" in raw and "span_s" not in raw:
        raise ValueError("A fixed envelope anchor requires span_s")
    out.update(level2=number("level2"), shape=sh)
    if sh in TRAPEZOIDS:
        if "attack_s" in raw or "release_s" in raw:
            if "timing" in raw:
                raise ValueError("Choose either seconds or percentages for the session trapezoid")
            out.update(attack_s=number("attack_s", True), release_s=number("release_s", True))
        else:
            timing = "/".join(map(str, _trapezoid_phases(raw.get("timing", DEFAULT_TIMING))))
            if timing != DEFAULT_TIMING:
                out["timing"] = timing
    elif "span_s" in raw:
        anchor = raw.get("anchor", "start")
        if anchor not in ("start", "center", "end"):
            raise ValueError("Session envelope anchor must be start, center or end")
        out.update(span_s=number("span_s", True), anchor=anchor)
    return out


def check_envelope_length(env, n, sr):
    """Fixed times stay fixed. Report an impossible window instead of stretching it."""
    if env:
        needed = env.get("span_s", env.get("attack_s", 0) + env.get("release_s", 0))
        if needed > n / sr + 1e-10:
            raise ValueError(f"Global envelope needs {needed:g} s; session is only {n/sr:g} s.")


def session_gain(env, sr, total, start, count):
    """Bed gain at absolute output samples, independent of joins, blocks and music loops."""
    pos = start + np.arange(count, dtype=float)
    end = max(total - 1, 1)
    sh = env.get("shape", "ramp")
    if "attack_s" in env:
        # Durations are actual frames, regardless of how long the plateau is.
        a = max(1, min(end, round(sr * env["attack_s"])))
        r = max(1, min(end - a, round(sr * env["release_s"])))
        edge = np.clip(np.minimum(pos / a, (end - pos) / r), 0, 1)
        w = (0.5 - 0.5 * np.cos(np.pi * edge)) if sh == "trapezoid smooth" else edge
        return _weighted_gain(env["level"], env["level2"], w)
    if "span_s" in env:
        span = max(1, min(end, round(sr * env["span_s"])))
        offset = (end - span) * {"start": 0.0, "center": 0.5, "end": 1.0}[env["anchor"]]
        w = shape_weight(sh, (pos - offset) / span)
        return _weighted_gain(env["level"], env["level2"], w)
    return level_curve(env["level"], env.get("level2"), sh, total, pos,
                       env.get("timing", DEFAULT_TIMING))


def shape_weight(shape, t, timing=DEFAULT_TIMING):
    """Weight of the FIRST value at t in [0, 1] (1: first, 0: second)."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    if shape == "ramp":
        return 1.0 - t
    if shape == "triangle":
        return 1.0 - np.abs(2.0 * t - 1.0)
    if shape in TRAPEZOIDS:
        attack, _, release = _trapezoid_phases(timing)
        pct = 100.0 * t
        edge = np.minimum(1.0, np.minimum(pct / attack, (100.0 - pct) / release))
        # A half-cosine on each edge joins the flat plateau with zero slope.
        return (0.5 - 0.5 * np.cos(np.pi * edge)) if shape == "trapezoid smooth" else edge
    if shape == "gaussian":
        edge = math.exp(-0.5 * (0.5 / _GAUSS_SIGMA) ** 2)
        return (np.exp(-0.5 * ((t - 0.5) / _GAUSS_SIGMA) ** 2) - edge) / (1.0 - edge)
    if shape in ("high-pass", "low-pass"):
        x = t if shape == "low-pass" else 1.0 - t
        k = _BODE_SLOPE
        lo, hi = np.logaddexp(0.0, -k * 0.5), np.logaddexp(0.0, k * 0.5)
        return 1.0 - (np.logaddexp(0.0, k * (x - 0.5)) - lo) / (hi - lo)
    raise ValueError(f"unknown level shape {shape!r} (expected one of {', '.join(LEVEL_SHAPES)})")


def level_curve(first, second, shape, n, positions, timing=DEFAULT_TIMING):
    """Linear gains at sample `positions` of a segment of n samples, moving
    from `first` to `second` along `shape`, interpolated in dB."""
    positions = np.asarray(positions, dtype=float)
    if second is None:
        return np.full(positions.shape, float(first))
    w = shape_weight(shape or "ramp", positions / max(n - 1, 1), timing)
    return _weighted_gain(first, second, w)


def _weighted_gain(first, second, w):
    d1 = 20.0 * math.log10(max(float(first), _LEVEL_FLOOR))
    d2 = 20.0 * math.log10(max(float(second), _LEVEL_FLOOR))
    return 10.0 ** ((d2 + (d1 - d2) * w) / 20.0)


def segment_gain(seg, which, default, n, start=0, count=None):
    """Gain of one level of a segment ("tone", "music" or "global") over its
    samples [start, start+count), the segment being n samples long: a float
    when the level does not move, one value per sample when it does."""
    k1, k2, ks = LEVEL_KEYS[which]
    first = seg.get(k1)
    first = float(default if first is None else first)
    if seg.get(k2) is None:
        return first
    count = n - start if count is None else count
    return level_curve(first, float(seg[k2]), seg.get(ks) or "ramp", n,
                       start + np.arange(count), seg.get(which + "_timing", DEFAULT_TIMING))


def level_peak(seg, which, default):
    """Highest gain a level reaches in the segment (headroom)."""
    k1, k2, _ = LEVEL_KEYS[which]
    first = seg.get(k1)
    first = float(default if first is None else first)
    return max(first, float(seg.get(k2) or 0.0))


def level_shape_text(shape, d1, d2, timing=DEFAULT_TIMING, duration=None):
    """What a level does over the segment, in words (dB values)."""
    if shape == "ramp":
        return f"{d1:.0f} -> {d2:.0f} dB"
    if shape in ("triangle", "gaussian"):
        return f"{d2:.0f} -> {d1:.0f} -> {d2:.0f} dB"
    if shape in TRAPEZOIDS:
        phases = timing + " %"
        if duration is not None and math.isfinite(duration) and duration > 0:
            phases = " + ".join(f"{duration * p / 100:g}" for p in _trapezoid_phases(timing)) + " s"
        return f"{d2:.0f} -> {d1:.0f} held -> {d2:.0f} dB\n{phases}"
    if shape == "high-pass":
        return f"{d2:.0f} -> {d1:.0f} dB, then held"
    if shape == "low-pass":
        return f"{d1:.0f} held, then -> {d2:.0f} dB"
    return f"{d1:.0f} dB"


def profile_caption(on, shape, d1, d2, timing=DEFAULT_TIMING, duration=None):
    """Include the name: smooth and linear trapezoids share numerical endpoints."""
    return (f"{shape}: {level_shape_text(shape, d1, d2, timing, duration)}"
            if on else "off: constant level")


def watch_profile(picker, variables, refresh):
    """Keep the caption live for variable writes and committed native menu selections."""
    for var in variables:
        var.trace_add("write", refresh)
    picker.bind("<<LevelProfileSelected>>", refresh, add="+")
    refresh()


def session_caption(env, duration):
    """Describe the saved or pending session envelope using audible time."""
    db = lambda gain: 20 * math.log10(max(gain, _LEVEL_FLOOR))
    if "level2" not in env:
        return f"Constant {db(env['level']):g} dB"
    sh = env["shape"]
    text = profile_caption(True, sh, db(env["level"]), db(env["level2"]),
                           env.get("timing", DEFAULT_TIMING), duration)
    if "attack_s" in env:
        a, r = env["attack_s"], env["release_s"]
        phases = (f"{a:g} + {max(0, duration-a-r):g} + {r:g} s" if duration else
                  f"{a:g} s in / {r:g} s out")
        text = text.split("\n")[0] + "\n" + phases
    elif "span_s" in env:
        text += f" | {env['span_s']:g} s at {env['anchor']}"
    if duration:
        check_envelope_length(env, duration, 1)
    return text


BANDS = {"Delta": 2.0, "Theta": 6.0, "Alpha": 10.0, "Beta": 18.0, "Gamma": 40.0}

CHAKRAS = ["Root", "Sacral", "Plexus", "Heart", "Throat", "3rd eye", "Crown"]
# The nine "sacred" Solfeggio frequencies as they circulate today. Only six are
# historical (396-852, from the Guido d'Arezzo hymn); 174, 285 and 963 are
# modern additions. The chakra mapping is modern too -- the Solfeggio come from
# a Latin hymn, the chakras from Indian tantra, and pairing them one to one is
# a convention, not a tradition. Offered for composition, measured by nothing.
SOLFEGGIO_9 = [174.0, 285.0, 396.0, 417.0, 528.0, 639.0, 741.0, 852.0, 963.0]

# What each frequency is CLAIMED to do, in the sound-healing literature. These
# are beliefs, not findings: none of them rests on a medical or scientific
# basis. They are listed so a user can find a frequency by intent instead of
# having to know the numbers by heart -- not as an endorsement.
SOLFEGGIO_CLAIMS = {
    174.0: "pain relief, grounding",
    285.0: "tissue regeneration",
    396.0: "releasing fear and guilt",
    417.0: "facilitating change",
    528.0: "the 'miracle' frequency, love, transformation",
    639.0: "relationships, communication",
    741.0: "intuition, self-expression",
    852.0: "spiritual order, higher intuition",
    963.0: "pineal gland, divine connection",
}

SOLFEGGIO_NOTE = (
    "The nine Solfeggio frequencies\n"
    "\n"
    "Sound waves used in sound therapy and meditation to encourage relaxation "
    "and a sense of wellbeing.\n"
    "\n"
    "IMPORTANT. Popular though they are for reducing stress, these frequencies "
    "rest on NO medical or scientific basis for treating any physical illness. "
    "They must never replace medical treatment.\n"
    "\n"
    "Six of the nine are historical (396-852, from a Latin hymn attributed to "
    "Guido d'Arezzo); 174, 285 and 963 are modern additions. Pairing them with "
    "the seven chakras is modern too -- the chakras come from Indian tantra, "
    "and the correspondence is a convention, not a tradition.\n"
    "\n"
    "The claimed virtues, as they circulate:\n"
    "\n"
    "  174 Hz  Pain relief. Said to ground, to ease physical pain and to bring "
    "a feeling of safety.\n"
    "  285 Hz  Tissue regeneration. Said to help repair tissue and harmonise "
    "the body's energy field.\n"
    "  396 Hz  Releasing fear. Said to help overcome guilt, anxiety and "
    "unconscious emotional blocks.\n"
    "  417 Hz  Facilitating change. Said to dispel negative energy and help "
    "move past old trauma.\n"
    "  528 Hz  The 'miracle' frequency, or frequency of love. The best known: "
    "associated with transformation, deep peace, and -- in alternative-medicine "
    "belief -- DNA repair.\n"
    "  639 Hz  Harmonising relationships. Said to favour communication, empathy "
    "and reconnection with others.\n"
    "  741 Hz  Awakening intuition. Said to clear cells of toxins and to "
    "stimulate self-expression.\n"
    "  852 Hz  Return to spiritual order. Said to raise consciousness and "
    "connect to a higher intuition.\n"
    "  963 Hz  Divine connection. Called the pineal gland frequency; said to "
    "aim at complete spiritual harmonisation.\n"
    "\n"
    "Every 'said to' above is exactly that. This tool renders the frequency "
    "accurately; it makes no claim about what the frequency does."
)

TUNINGS = {
    "A=440 (notes)": [261.6, 293.7, 329.6, 349.2, 392.0, 440.0, 493.9],
    "C=256":         [256.0, 288.0, 320.0, 341.3, 384.0, 432.0, 480.0],
    "Solfeggio":     [396.0, 417.0, 528.0, 639.0, 741.0, 852.0, 963.0],
}


# ── Parameter plausibility ───────────────────────────────────────────────────
# These are physiological limits of the *perception*, not opinions about what
# sounds nice. A binaural beat is built by phase comparison in the brainstem;
# outside the range where that comparison works, there is simply no beat to
# entrain to, however carefully the file is rendered.

CARRIER_BEST = (300.0, 600.0)   # Oster 1973: beat clearest in this window
CARRIER_MAX  = 1000.0           # perception fades above; essentially gone by 1500
BEAT_BINAURAL_MAX = 30.0        # above this the two tones separate perceptually


def check_parameters(mode, carrier, beat, duration=None, headphones_ack=True):
    """Return a list of (level, message). level is 'error' | 'warn' | 'info'.

    Written to say what is KNOWN, not what is hoped: the carrier and beat
    limits come from the perception mechanism, the mode advice from which
    delivery method the published work on that band actually used.
    """
    out = []
    if mode == 'binaural':
        if carrier > CARRIER_MAX:
            out.append(('error',
                f"Carrier {carrier:.0f} Hz is above ~{CARRIER_MAX:.0f} Hz: the "
                f"brainstem phase comparison that creates a binaural beat stops "
                f"working there, so no beat is perceived at all. Lower the carrier "
                f"or switch to isochronic, which has no such limit."))
        elif not (CARRIER_BEST[0] <= carrier <= CARRIER_BEST[1]):
            out.append(('warn',
                f"Carrier {carrier:.0f} Hz is outside the {CARRIER_BEST[0]:.0f}-"
                f"{CARRIER_BEST[1]:.0f} Hz window where the beat is clearest "
                f"(Oster, 1973). It still works, less distinctly."))
        if beat > BEAT_BINAURAL_MAX:
            out.append(('error',
                f"A {beat:.0f} Hz binaural beat is past the point where the two "
                f"tones fuse into a beat -- they are heard as two separate tones. "
                f"Gamma-range work (40 Hz) uses click trains or flicker, i.e. "
                f"ISOCHRONIC delivery. Switch mode for this band."))
        if headphones_ack:
            out.append(('info',
                "Binaural REQUIRES headphones: each ear must receive its own tone. "
                "On speakers the two mix in the air and the effect is zero."))
    if mode in ('isochronic', 'monaural'):
        out.append(('info',
            f"{mode.capitalize()} works on speakers and has no carrier limit -- "
            f"the amplitude modulation is in the signal itself."))
    if beat <= 0:
        out.append(('error', "Beat frequency must be above 0 Hz."))
    if duration is not None and duration < 300:
        out.append(('warn',
            f"{duration:.0f}s is short: published protocols typically run "
            f"10-30 minutes, and effects are usually measured after several "
            f"minutes of exposure."))
    return out


HONESTY_NOTE = (
    "Technical honesty. This tool renders binaural, isochronic and monaural "
    "beats accurately -- the signal is what it claims to be. What it CANNOT "
    "claim is the effect.\n\n"
    "The entrainment hypothesis (brainwaves synchronising to the beat) remains "
    "contested: a 2023 systematic review of 14 studies found 5 supporting it, "
    "8 contradicting it, 1 mixed, and concluded the question cannot be settled "
    "yet. A 2025 randomised study across 16 configurations did find reliable "
    "entrainment, but benefits appeared only for particular combinations of "
    "frequency, carrier, masking noise and timing -- wrong settings gave no "
    "effect or reversed it.\n\n"
    "Clinical effects are better documented than the mechanism: a 2025 "
    "meta-analysis of 15 randomised trials (>1000 surgical patients) found "
    "reduced anxiety and post-operative pain versus non-binaural control audio. "
    "Whether that works through entrainment or through something else is not "
    "established.\n\n"
    "Chakra and Solfeggio frequencies are a tuning convention offered here for "
    "composition, with no measured physiological basis. Presets are starting "
    "points, not protocols."
)


BOWL_PARTIALS = [(1.0, 1.0), (2.75, 0.5), (5.18, 0.35), (8.16, 0.20), (11.66, 0.12)]

# A real bowl is a set of INDEPENDENT vibration modes, not a harmonic series.
# Each mode has its own frequency, its own loudness, its own decay time and --
# because the hammered bowl is never perfectly circular -- its own beat rate:
# the asymmetry splits each mode into two close frequencies whose interference
# gives that slow pulsing. Measuring a bowl with a phone analyser gives exactly
# this table, which is why it is editable rather than derived from ratios.
#
# freq_hz, amplitude (0-1), decay_s (time to fall ~63%), beat_hz (0 = no beat)
BOWL_PRESETS = {
    "Generic small":  [(432.0, 1.00, 18.0, 1.4),
                       (1188.0, 0.50, 6.0, 3.0),
                       (2238.0, 0.30, 2.5, 4.5)],
    "Generic medium": [(256.0, 1.00, 35.0, 0.9),
                       (704.0, 0.55, 12.0, 2.1),
                       (1326.0, 0.32, 5.0, 3.4),
                       (2089.0, 0.18, 2.5, 5.0)],
    "Generic large":  [(148.0, 1.00, 60.0, 0.6),
                       (407.0, 0.60, 22.0, 1.3),
                       (767.0, 0.35, 9.0, 2.2),
                       (1208.0, 0.20, 4.0, 3.1),
                       (1726.0, 0.12, 2.0, 4.0)],
}



def analyse_bowl_wav(path, sr_target=44100, max_modes=16,
                     floor_db=-55.0, min_amp=0.02):
    """Extract a bowl's vibration modes from a recording.

    Returns [(freq_hz, amp, decay_s, beat_hz), ...].

    Method, and why each step: a struck bowl rings its modes at once, so the
    spectrum of the whole take shows them as clear peaks -- that gives the
    frequencies. Each mode is then band-pass filtered on its own and its
    envelope followed: the slope of log(envelope) is the decay time, and the
    envelope's own ripple is the beat rate (the split pair inside that mode).
    Measuring the beat per mode is the point -- a single global beat is exactly
    the approximation that made the synthetic bowl sound wrong.
    """
    import numpy as np
    import soundfile as _sf
    y, sr = _sf.read(path, dtype="float32", always_2d=False)
    if getattr(y, "ndim", 1) > 1:
        y = y.mean(axis=1)
    if len(y) < sr // 2:
        return []

    # 1. Peaks of the long-term spectrum -> candidate mode frequencies
    # np.ceil rounds UP, so on a take shorter than the next power of two the
    # window was longer than the slice and the multiply failed outright -- a
    # 10 s file asked for 524288 samples and got 441000. Floor instead, and
    # never ask for more than there is.
    n = int(2 ** np.floor(np.log2(min(len(y), sr * 8))))
    if n < 1024:
        return []
    seg = y[:n] * np.hanning(n)
    mag = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    keep = (freqs > 60) & (freqs < min(6000, sr / 2 - 100))
    mag, freqs = mag[keep], freqs[keep]
    if not len(mag):
        return []
    peak = mag.max()
    # -55 dB, not -38: the upper modes of a bowl are genuinely quiet (the third
    # mode of the test bowl sits at -21 dB before smoothing and lower after) and
    # a tighter floor simply drops them. Weak candidates are filtered later by
    # amplitude and by the 3% spacing rule.
    thr = peak * (10 ** (floor_db / 20.0))
    # Smooth before peak-picking: each mode is a DOUBLET (f and f+beat), so raw
    # bins wobble and a strict local-maximum test finds nothing. The smoothing
    # width is a few bins -- wide enough to merge the pair, narrow enough to
    # keep two distinct modes apart.
    w = max(3, int(round(3.0 / max(freqs[1] - freqs[0], 1e-9))))
    if w % 2 == 0:
        w += 1
    sm = np.convolve(mag, np.ones(w) / w, mode="same")
    cand = []
    for i in range(2, len(sm) - 2):
        if sm[i] > thr and sm[i] >= sm[i-1] and sm[i] >= sm[i+1]:
            # parabolic interpolation for sub-bin accuracy
            # Parabolic interpolation for sub-bin accuracy. The denominator is
            # near zero on a smoothed peak and can be NEGATIVE, so clamping it
            # with max(x, 1e-12) turned it into a division by 1e-12 and threw
            # the frequency into the millions. Guard on magnitude, and keep the
            # correction inside one bin, which is all it can legitimately be.
            a, b, c = sm[i-1], sm[i], sm[i+1]
            den = a - 2.0 * b + c
            d = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
            d = float(np.clip(d, -0.5, 0.5))
            cand.append((float(freqs[i] + d * (freqs[1] - freqs[0])), float(b)))
    if not cand:
        return []
    cand.sort(key=lambda t: -t[1])
    # drop peaks within 3% of a stronger one (same mode, adjacent bins)
    picked = []
    for f, a in cand:
        if all(abs(f - pf) / pf > 0.03 for pf, _ in picked):
            picked.append((f, a))
        if len(picked) >= max_modes:
            break
    picked.sort(key=lambda t: t[0])
    amax = max(a for _, a in picked)

    # 2. Per-mode envelope -> decay time and beat rate
    from numpy.fft import rfft as _rfft, rfftfreq as _rfreq
    out = []
    N = len(y)
    Y = np.fft.rfft(y)
    ff = np.fft.rfftfreq(N, 1.0 / sr)
    for f, a in picked:
        bw = max(12.0, f * 0.04)
        band = np.zeros_like(Y)
        m = (ff > f - bw) & (ff < f + bw)
        band[m] = Y[m]
        comp = np.fft.irfft(band, n=N)
        env = np.abs(comp)
        w = max(1, int(0.02 * sr))
        env = np.convolve(env, np.ones(w) / w, mode="same")
        if env.max() <= 0:
            continue
        # decay: slope of log envelope over the part that is still above noise
        i0 = int(np.argmax(env))
        tail = env[i0:]
        good = tail > tail.max() * 0.08
        k = int(np.sum(good))
        if k > sr // 8:
            t = np.arange(k) / sr
            lg = np.log(np.maximum(tail[:k], 1e-12))
            slope = np.polyfit(t, lg, 1)[0]
            decay = float(-1.0 / slope) if slope < -1e-6 else 30.0
        else:
            decay = 30.0
        decay = float(min(max(decay, 0.3), 120.0))
        # beat: ripple frequency of that mode's own envelope
        e = tail[:k] if k > sr // 4 else tail
        e = e - e.mean()
        if len(e) > sr // 2:
            E = np.abs(_rfft(e * np.hanning(len(e))))
            EF = _rfreq(len(e), 1.0 / sr)
            band2 = (EF > 0.2) & (EF < 20.0)
            beat = float(EF[band2][np.argmax(E[band2])]) if band2.any() else 0.0
            if E[band2].max() < E.mean() * 3:
                beat = 0.0                       # ripple not convincing
        else:
            beat = 0.0
        # Seven fields, like everything else that handles modes: delivery and
        # band default to the measured behaviour, ramp to none. Returning
        # 4-tuples worked only because normalise_mode padded them, which hid
        # the inconsistency until something unpacked the result directly.
        rel = float(a / amax)
        # Below a couple of percent of the strongest mode we are picking up
        # measurement noise, not the bowl: those rows come with tell-tale
        # nonsense such as a 1700 Hz partial ringing for 30 s (the fallback
        # value when the decay fit fails) or the same mode found twice a few
        # Hz apart. Dropping them keeps the table readable and changes nothing
        # audible -- raise min_amp to 0 to see everything.
        if rel < min_amp:
            continue
        out.append((round(f, 1), round(rel, 3),
                    round(decay, 1), round(beat, 2), 0.0, "mono", "none", 0.0,
                    0.5, 0.0, 0.0, 1.0))
    if not out:
        return []
    return out





def transpose_bowl_modes(modes, target_hz, scale_decay=True):
    """Move a measured bowl to another fundamental, keeping its identity.

    A bowl's character lives in the RATIOS between its modes, their decays and
    their beat rates -- not in its absolute pitch. Scaling all of it by one
    factor is the same as playing a bowl of a different size from the same
    workshop, which is what a set of tuned bowls is.

    A beat forced onto a band is NOT scaled: it was chosen, not measured, so it
    stays where it was put. Neither are the per-mode levels, duty, stereo offset
    or rotation -- those are choices too.
    """
    if not modes or not target_hz or target_hz <= 0:
        return list(modes or [])
    f0 = float(normalise_mode(modes[0])[0])
    if f0 <= 0:
        return list(modes)
    k = float(target_hz) / f0
    out = []
    for mm in modes:
        f, a, d, b, bdb, dl, bd, rp, du, sp, rr, rd, ss, so = normalise_mode(mm)
        nd = (d / k) if (scale_decay and k > 0) else d
        nb = b if bd in BANDS else b * k
        nr = rp if bd in BANDS else rp * k
        out.append((round(f * k, 1), a, round(max(nd, 0.05), 2), round(nb, 2),
                    bdb, dl, bd, round(nr, 2), du, sp, rr, rd, ss, so))
    return out










def _mode_fields(m):
    """Normalise a mode row to 7 fields, accepting the old 4-field form.

    (freq, amp, decay, beat, delivery, beat_ref, ramp_to)

    delivery : how THIS partial is presented -- 'mono' sums the detuned pair in
               both ears (a real acoustic beat), 'binaural' sends one tone to
               each ear, 'isochronic' gates the partial on and off.
    beat_ref : a band name that REPLACES the measured beat, so a bowl can be
               driven at theta or alpha instead of its own geometry. Empty or
               'none' keeps what was measured.
    ramp_to  : end value of a beat ramp over the segment; 0 means no ramp.
    """
    m = tuple(m) + ("", "", 0.0)
    f, a, d, b = float(m[0]), float(m[1]), float(m[2]), float(m[3])
    dl = str(m[4] or "mono").lower()
    if dl not in BOWL_DELIVERY:
        dl = "mono"
    ref = str(m[5] or "").strip()
    ramp = float(m[6] or 0.0)
    # A band name overrides the measured beat: this is composition, not the
    # bowl's own physics, which is why it is opt-in per partial.
    if ref and ref.lower() not in ("none", "-", ""):
        for k, v in BANDS.items():
            if k.lower() == ref.lower():
                b = float(v)
                break
    return f, a, d, b, dl, ref, ramp


# How a mode's beat is delivered. 'none' keeps the measured pair (two close
# frequencies summed in both ears -- a real acoustic beat, which is what a bowl
# actually does). The others impose a delivery on that partial.
MODE_DELIVERY = ("none", "binaural", "isochronic", "monaural")



def analyse_drone_wav(path, max_modes=12, floor_db=-45.0, min_amp=0.02):
    """Extract the modes of a SUSTAINED sound: didgeridoo, saxophone, tanpura.

    analyse_bowl_wav() assumes a struck sound -- it fits the slope of each
    partial's decay to get decay_s, and on a sustained note there is no decay
    to fit: the fit fails, falls back to 30 s, and the frequencies that do come
    out are measured on an attack that never happened. Hence a second reader.

    What changes:
      - the analysis window is the STEADY part, skipping the attack and the
        release, because that is where a sustained sound is itself;
      - amplitudes are averaged over that window instead of read at the peak;
      - decay_s is not measured but set long, so the mode rings rather than
        dies -- a drone has no decay, and the column still has to hold
        something;
      - the beat is the ripple of each partial's own envelope, which on a wind
        instrument is the breath, and on a tanpura the string pair.

    Returns the same twelve-field modes as the bowl reader.
    """
    import numpy as np
    import soundfile as _sf
    y, sr = _sf.read(path, dtype="float32", always_2d=False)
    if getattr(y, "ndim", 1) > 1:
        y = y.mean(axis=1)
    if len(y) < sr // 2:
        return []

    # ── steady part ──────────────────────────────────────────────────────────
    # Envelope in 20 ms steps; keep what sits above 60% of the median of the
    # loud half, then drop 15% at each end. On a note held for a few seconds
    # this lands squarely inside it; on a phrase it will pick the longest
    # stable stretch, which is the best that can be done without asking.
    hop = max(1, int(0.02 * sr))
    env = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2))
                    for i in range(0, max(len(y) - hop, 1), hop)])
    if not len(env):
        return []
    strong = env > np.median(env[env > np.percentile(env, 50)]) * 0.6
    idx = np.flatnonzero(strong)
    if len(idx) < 5:
        i0, i1 = 0, len(y)
    else:
        a, b = idx[0] * hop, min(len(y), (idx[-1] + 1) * hop)
        margin = int(0.15 * (b - a))
        i0, i1 = a + margin, b - margin
    seg = y[i0:i1]
    if len(seg) < sr // 4:
        seg = y
    steady_s = len(seg) / sr

    # ── spectrum of the steady part ──────────────────────────────────────────
    # Zero-pad to four times the window. A 40 Hz fundamental analysed over 8 s
    # still lands between bins -- parabolic interpolation recovers some of it,
    # but padding gives the interpolator a finer grid to work on and takes the
    # low end from ~2.5% error to well under 1%. Costs nothing but memory.
    n = int(2 ** np.floor(np.log2(min(len(seg), sr * 8))))
    if n < 1024:
        return []
    nfft = n * 4
    win = np.zeros(nfft, dtype=np.float64)
    win[:n] = seg[:n] * np.hanning(n)
    mag = np.abs(np.fft.rfft(win))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    keep = (freqs > 40) & (freqs < min(8000, sr / 2 - 100))
    mag, freqs = mag[keep], freqs[keep]
    if not len(mag):
        return []
    thr = mag.max() * (10 ** (floor_db / 20.0))
    df = freqs[1] - freqs[0]
    w = max(3, int(round(4.0 / max(df, 1e-9))))
    if w % 2 == 0:
        w += 1
    sm = np.convolve(mag, np.ones(w) / w, mode="same")

    cand = []
    for i in range(2, len(sm) - 2):
        if sm[i] > thr and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]:
            a3, b3, c3 = sm[i - 1], sm[i], sm[i + 1]
            den = a3 - 2.0 * b3 + c3
            d = 0.5 * (a3 - c3) / den if abs(den) > 1e-9 else 0.0
            cand.append((float(freqs[i] + float(np.clip(d, -0.5, 0.5)) * df),
                         float(b3)))
    if not cand:
        return []
    cand.sort(key=lambda t: -t[1])
    picked = []
    for f, a in cand:
        if all(abs(f - pf) / pf > 0.03 for pf, _ in picked):
            picked.append((f, a))
        if len(picked) >= max_modes:
            break
    picked.sort(key=lambda t: t[0])
    amax = max(a for _, a in picked)

    # ── per-mode amplitude and breath ────────────────────────────────────────
    N = len(seg)
    Y = np.fft.rfft(seg)
    ff = np.fft.rfftfreq(N, 1.0 / sr)
    out = []
    for f, a in picked:
        rel = float(a / amax)
        if rel < min_amp:
            continue
        bw = max(15.0, f * 0.03)
        band = np.zeros_like(Y)
        band[(ff > f - bw) & (ff < f + bw)] = Y[(ff > f - bw) & (ff < f + bw)]
        comp = np.abs(np.fft.irfft(band, n=N))
        k = max(1, int(0.02 * sr))
        e = np.convolve(comp, np.ones(k) / k, mode="same")
        e = e[int(0.05 * len(e)):int(0.95 * len(e))]
        beat = 0.0
        if len(e) > sr // 2:
            ec = e - e.mean()
            E = np.abs(np.fft.rfft(ec * np.hanning(len(ec))))
            EF = np.fft.rfftfreq(len(ec), 1.0 / sr)
            m = (EF > 0.2) & (EF < 15.0)
            if m.any() and E[m].max() > E.mean() * 3:
                beat = float(EF[m][np.argmax(E[m])])
        # No decay to measure: give the mode a ring long enough that it never
        # restarts inside a normal segment, scaled down a little for the
        # higher partials so the timbre still opens and settles.
        dec = round(max(30.0, min(300.0, 240.0 * (picked[0][0] / f) ** 0.5)), 1)
        out.append((round(f, 1), round(rel, 3), dec, round(beat, 2),
                    -40.0, "mono", "none", 0.0, 0.5, 0.0, 0.0, 1.0))
    if not out:
        return []
    print(f"[*] steady part: {steady_s:.1f}s, {len(out)} mode(s)")
    return out



def analyse_any_wav(path, **kw):
    """Read a recording and pick the right analyser for it.

    Struck and sustained sounds need different readers -- the struck one fits a
    decay slope that does not exist on a held note -- but asking the user which
    it is puts the burden in the wrong place, and "a bowl" is not the answer:
    the same bowl struck or bowed needs different readers.

    The decision is measured, not guessed. A struck sound spends little time
    near its peak and starts far louder than it ends; a held one sits at its
    level throughout. Measured on synthetic cases: 26% vs 93% of the time above
    half peak, and a start/end ratio of 7.4 vs 1.0. The thresholds sit in the
    gap, and the choice is printed so it can be overridden.
    """
    import numpy as np
    import soundfile as _sf
    y, sr = _sf.read(path, dtype="float32", always_2d=False)
    if getattr(y, "ndim", 1) > 1:
        y = y.mean(axis=1)
    if len(y) < sr // 2:
        return [], "struck"
    hop = max(1, int(0.02 * sr))
    e = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2))
                  for i in range(0, max(len(y) - hop, 1), hop)])
    if not len(e):
        return [], "struck"
    e = e / (e.max() + 1e-12)
    above = float(np.mean(e > 0.5))
    n = len(e)
    ratio = float(e[:max(1, n // 4)].mean() / (e[-max(1, n // 4):].mean() + 1e-12))
    # A held note is not just flat: it RISES into place and falls away at the
    # end, because someone started and stopped playing. A bowl with a very long
    # ring looks flat over a short take -- 100% above half peak, start/end 1.3 --
    # and would pass for held on those two numbers alone. What separates them is
    # the attack: struck sounds are already at full level in the first tenth of
    # a second, held ones take longer to get there.
    rise = float(np.argmax(e >= 0.9)) * 0.02 if np.any(e >= 0.9) else 0.0
    sustained = above > 0.5 and ratio < 3.0 and rise > 0.15
    kind = "drone" if sustained else "struck"
    print(f"[*] {kind}: {above * 100:.0f}% of the take near its peak, "
          f"start/end {ratio:.1f}, reaches full level in {rise:.2f}s")
    modes = analyse_drone_wav(path, **kw) if sustained else analyse_bowl_wav(path, **kw)
    return modes, kind


def parse_bowl_modes(text):
    """Read a bowl table. One mode per line, whitespace separated:

        freq_hz amp decay_s beat_hz beat_dB delivery band ramp_hz
        duty stereo_phase rot_rpm rot_depth strike_s strike_offset

    Only the frequency is required; every later field falls back to the value
    that reproduces the plain measured behaviour. A 4-column table -- or a bare
    list of frequencies off a phone analyser -- still parses.

      beat_dB  : level of the beating partner, relative to the mode. 0 = full
                 beating, -20 = a shimmer. Each mode can beat as strongly or as
                 discreetly as you like.
      delivery : mono (two tones summed) | bina (one per ear) | iso (gated)
      band     : force the beat onto delta/theta/alpha/beta/gamma instead of the
                 measured value. The bowl then stops being the bowl that was
                 measured -- a composition choice, not a measurement.
      ramp_hz  : beat target at the end of the segment, 0 = steady
      duty     : gate width, iso only
      stereo_phase : offset of the gate between ears, iso only
      rot_rpm / rot_depth : this mode's own slow pan
      strike_s      : own strike period in seconds, 0 = with the whole bowl
      strike_offset : delay before this mode's first strike, in seconds
    """
    modes = []
    for raw in (text or "").splitlines():
        line = raw.split("#")[0].strip().replace(",", " ")
        if not line:
            continue
        p = line.split()
        try:
            f = float(p[0])
        except ValueError:
            continue
        if f <= 0:
            continue

        def num(i, default):
            try:
                return float(p[i])
            except (IndexError, ValueError):
                return default

        a = num(1, 1.0)
        d = num(2, max(2.0, 40.0 * (modes[0][0] if modes else f) / f))
        b = num(3, 0.0)
        bdb = num(4, 0.0)
        dl = p[5].lower() if len(p) > 5 else "mono"
        if dl not in ("mono", "bina", "iso"):
            dl = "mono"
        bd = p[6].capitalize() if len(p) > 6 else "none"
        if bd not in BANDS:
            bd = "none"
        modes.append((f, max(0.0, a), max(0.05, d), max(0.0, b),
                      min(0.0, bdb), dl, bd, max(0.0, num(7, 0.0)),
                      min(0.9, max(0.1, num(8, 0.5))),
                      min(0.5, max(0.0, num(9, 0.0))),
                      max(0.0, num(10, 0.0)),
                      min(1.0, max(0.0, num(11, 1.0))),
                      max(0.0, num(12, 0.0)),
                      max(0.0, num(13, 0.0))))
    return modes


def bowl_name_from_text(text):
    """The name stored in a .bowl file ('# name: ...'), or ''."""
    for raw in (text or "").splitlines():
        line = raw.strip()
        if line.lower().startswith("# name:"):
            return line.split(":", 1)[1].strip()
    return ""


def mode_beat(mode, duration, sr, n, cycle_s=None):
    """The beat curve for one mode: measured value, or a forced band, ramped.

    Returns an array so a ramp is followed sample by sample -- reading only the
    start value is exactly the bug that made ramps come out flat.

    cycle_s repeats the ramp on that period instead of spreading it over the
    whole segment. Without it a 6->40 Hz ramp in a 300 s segment takes five
    minutes and is inaudible, while the same ramp in the 12 s looped preview is
    obvious -- the preview was promising something the segment never delivered.
    With the bowl this also matches what the ear expects: the ramp restarts on
    each strike, like the envelope.
    """
    f, a, d, b, bdb, dl, bd, rp = normalise_mode(mode)[:8]
    start = float(BANDS[bd]) if bd in BANDS else float(b)
    end = float(rp) if rp > 0 else start
    if abs(end - start) < 1e-9:
        return np.full(n, start)
    if cycle_s and cycle_s > 0:
        t = np.arange(n) / float(sr)
        frac = np.mod(t, float(cycle_s)) / float(cycle_s)
        return start + (end - start) * frac
    return np.linspace(start, end, n)


def strike_envelope(t, decay, period, offset=0.0, explicit=False, sr=44100):
    """Envelope of one mode struck every `period` seconds from `offset`.

    Automatic strikes (explicit=False) reproduce the historic behaviour exactly:
    the envelope simply restarts, cutting the tail.

    Explicit strikes let the previous strikes keep ringing, as a real bowl does
    when it is struck again while still sounding: the tails add up. Summed over
    every strike so far this is a geometric series, so no loop is needed. A
    4 ms attack softens each new strike. Nothing sounds before `offset`.
    """
    period = max(float(period), 0.05)
    dec = max(float(decay), 0.05)
    tm = t - float(offset)
    alive = tm >= 0.0
    tmp = np.where(alive, tm, 0.0)
    x = np.mod(tmp, period)
    if not explicit:
        return np.where(alive, np.exp(-x / dec), 0.0)
    k = np.floor(tmp / period)                   # strikes before the current one
    r = math.exp(-period / dec)
    tail = (1.0 - r ** (k + 1.0)) / (1.0 - r) if r < 1.0 else (k + 1.0)
    env = np.exp(-x / dec) * tail
    atk = np.clip(x / 0.004, 0.0, 1.0)
    # the attack only shapes the NEW strike, not the ringing tail underneath
    env = env - np.exp(-x / dec) * (1.0 - atk)
    return np.where(alive, env, 0.0)


def strike_gain(decay, period, explicit):
    """Steady-state level reached by overlapping strikes (1 when automatic)."""
    if not explicit:
        return 1.0
    r = math.exp(-max(period, 0.05) / max(decay, 0.05))
    return 1.0 / (1.0 - r) if r < 1.0 else 1.0


def normalise_mode(mode):
    """Accept a short mode and always hand back fourteen fields.

    freq, amp, decay_s, beat_hz, beat_db, delivery, band, ramp_hz,
    duty, stereo_phase, rot_rpm, rot_depth, strike_s, strike_offset

    strike_s 0 means "automatic": the mode is struck together with the rest of
    the bowl, every longest-decay seconds -- the historic behaviour. A value
    above 0 gives the mode its own strike period, and strike_offset delays its
    first strike. Several bowls in one table can then be played each at their
    own pace, like a practitioner with a set of bowls in front of them.

    Old 4- and 7-field tables still parse: the extra fields take the values
    that reproduce the previous behaviour, so nothing that worked stops
    working.
    """
    d = [None, 1.0, 10.0, 0.0, 0.0, "mono", "none", 0.0, 0.5, 0.0, 0.0, 1.0,
         0.0, 0.0]
    m = list(mode) + d[len(mode):]
    return (float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]),
            str(m[5]), str(m[6]), float(m[7]), float(m[8]), float(m[9]),
            float(m[10]), float(m[11]), max(0.0, float(m[12])),
            max(0.0, float(m[13])))


def bowl_modes_to_text(modes, name=""):
    head = f"# name: {name}\n" if name else ""
    head += ("# freq_hz amp decay_s beat_hz beat_dB delivery band ramp_hz "
             "duty stereo rot_rpm rot_depth strike_s strike_offset\n")
    out = []
    for mm in modes:
        f, a, d, b, bdb, dl, bd, rp, du, sp, rr, rd, ss, so = normalise_mode(mm)
        out.append(f"{f:g} {a:g} {d:g} {b:g} {bdb:g} {dl} {bd} {rp:g} "
                   f"{du:g} {sp:g} {rr:g} {rd:g} {ss:g} {so:g}")
    return head + "\n".join(out)





NOISE_COLORS = ["pink", "white", "brown"]

MODES = ("binaural", "isochronic", "monaural", "bowl")


def parse_segments(text):
    """Parse a 'segments' list pasted by the user.
    Accepts: a raw literal list, or a full snippet containing
    'segments = [...]'. Ramps (10, 6) are supported (tuples)."""
    text = text.strip()
    if not text:
        raise ValueError("Empty text.")
    # case 1: the text IS the list
    try:
        val = ast.literal_eval(text)
        if isinstance(val, list):
            return val
    except (ValueError, SyntaxError):
        pass
    # case 2: snippet containing 'segments = [...]'
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise ValueError(f"Invalid Python: {e}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "segments" for t in node.targets):
                try:
                    return ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    raise ValueError(
                        "The 'segments' list is not a literal "
                        "(comprehensions/variables not supported). "
                        "Paste an explicit list of dictionaries.")
    raise ValueError("No 'segments' list found in the text.")


def validate_segment(seg):
    """Validate/normalize a segment. Raises ValueError if invalid."""
    seg = dict(seg)
    mode = seg.get("mode")
    if mode not in MODES:
        raise ValueError(f"invalid mode: {mode!r} (expected {MODES})")
    for k in ("carrier", "duration", "beat"):
        if k not in seg:
            raise ValueError(f"missing key: {k!r}")
    b = seg["beat"]
    if isinstance(b, list):
        b = tuple(b)
    if isinstance(b, tuple):
        if len(b) != 2:
            raise ValueError("a 'beat' ramp must have 2 values (start, end)")
        seg["beat"] = (float(b[0]), float(b[1]))
    elif isinstance(b, (int, float)):
        seg["beat"] = float(b)
    else:
        raise ValueError("'beat' must be a number or (start, end)")
    seg["carrier"] = float(seg["carrier"])
    seg["duration"] = float(seg["duration"])
    if mode == "isochronic":
        seg["duty"] = float(seg.get("duty", 0.5))
    # Beat level travels WITH the segment: a session that alternates a quiet
    # theta bed and a foreground isochronic cue needs a different balance in
    # each part, and a single global value cannot express that.
    seg["tone_level"] = float(seg.get("tone_level", 1.0))
    # Optional level of the GLOBAL music while this segment plays. Absent =
    # the session's global level.
    if seg.get("global_level") is not None:
        seg["global_level"] = float(seg["global_level"])
    else:
        seg.pop("global_level", None)
    if seg.get("bowl_name"):
        seg["bowl_name"] = str(seg["bowl_name"])
    else:
        seg.pop("bowl_name", None)
    if seg.get("music"):
        seg["music"] = resolve_music(str(seg["music"]))
        seg["music_level"] = float(seg.get("music_level", 0.25))
        loop = seg.get("music_loop", True)
        if not isinstance(loop, bool):
            raise ValueError("music_loop must be True or False")
        seg["music_loop"] = loop
    else:
        seg.pop("music", None)
        seg.pop("music_level", None)
        seg.pop("music_loop", None)
        seg.pop("music_level2", None)
        seg.pop("music_shape", None)
    # Second value and shape of each level (3.11.2); without a second value
    # the shape means nothing and is dropped.
    for which, (_, k2, ks) in LEVEL_KEYS.items():
        kt = which + "_timing"
        if seg.get(k2) is None:
            seg.pop(k2, None)
            seg.pop(ks, None)
            seg.pop(kt, None)
            continue
        seg[k2] = float(seg[k2])
        if not np.isfinite(seg[k2]) or seg[k2] < 0:
            raise ValueError(f"{k2} must be finite and nonnegative")
        seg[ks] = seg.get(ks) or "ramp"
        if seg[ks] not in LEVEL_SHAPES:
            raise ValueError(f"{ks} must be one of {', '.join(LEVEL_SHAPES)}")
        if seg[ks] not in TRAPEZOIDS or seg.get(kt) in (None, DEFAULT_TIMING):
            seg.pop(kt, None)
        else:
            seg[kt] = "/".join(map(str, _trapezoid_phases(seg[kt])))
    for key in ('carrier', 'duration', 'tone_level', 'drone', 'noise', 'music_level',
                'global_level', 'duck', 'rot_rpm', 'rot_depth', 'stereo_phase'):
        if key in seg:
            seg[key] = float(seg[key])
            if not np.isfinite(seg[key]):
                raise ValueError(f"{key} must be finite")
    for key in ('carrier', 'duration'):
        if seg[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ('tone_level', 'drone', 'noise', 'music_level', 'global_level', 'rot_rpm'):
        if seg.get(key, 0) < 0:
            raise ValueError(f"{key} must be nonnegative")
    beats = seg['beat'] if isinstance(seg['beat'], tuple) else (seg['beat'],)
    if any(not np.isfinite(b) or b < 0 for b in beats):
        raise ValueError("beat must be finite and nonnegative")
    if not 0 <= seg.get('duck', 0) <= 0.9 or not 0 <= seg.get('rot_depth', 1) <= 1:
        raise ValueError("duck must be in [0, .9] and rot_depth in [0, 1]")
    if mode == 'isochronic' and not 0 < seg['duty'] < 1:
        raise ValueError("duty must be in (0, 1)")
    if seg.get('noise_color', 'pink') not in ('white', 'pink', 'brown'):
        raise ValueError("noise_color must be white, pink or brown")
    return seg


def segments_to_text(segments, global_music=None, session=None):
    """Serialize a list of segments into copyable Python code.

    Everything a segment carries is written, not just the first few fields: a
    session saved with a measured bowl, a rotation or a per-segment drone must
    come back as it was. Only values that differ from the default are emitted,
    so a plain segment stays a short readable line.
    """
    lines = ["segments = ["]
    for s in segments:
        b = s["beat"]
        bs = f"({b[0]:g}, {b[1]:g})" if isinstance(b, tuple) else f"{b:g}"
        parts = [f'"mode": "{s["mode"]}"', f'"carrier": {s["carrier"]:g}',
                 f'"beat": {bs}', f'"duration": {s["duration"]:g}']
        if s.get("mode") == "isochronic":
            parts.append(f'"duty": {s.get("duty", 0.5):g}')
        for key, default in (("stereo_phase", 0.0), ("tone_level", 1.0),
                             ("rot_rpm", 0.0), ("rot_depth", 1.0),
                             ("drone", 0.0), ("noise", 0.0), ("duck", 0.0)):
            v = float(s.get(key, default))
            if abs(v - default) > 1e-9:
                parts.append(f'"{key}": {v:g}')
        if float(s.get("noise", 0.0)) > 0:
            parts.append(f'"noise_color": {s.get("noise_color", "pink")!r}')
        def append_pair(which):
            _, k2, ks = LEVEL_KEYS[which]
            if s.get(k2) is not None:
                shape = s.get(ks) or "ramp"
                parts.extend([f'"{k2}": {float(s[k2]):g}', f'"{ks}": {shape!r}'])
                kt = which + "_timing"
                if shape in TRAPEZOIDS and s.get(kt) not in (None, DEFAULT_TIMING):
                    parts.append(f'"{kt}": {s[kt]!r}')

        append_pair("tone")
        for flag in ("level_drone", "level_noise"):
            if s.get(flag):
                parts.append(f'"{flag}": True')
        if s.get("tuning"):
            parts.append(f'"tuning": {s["tuning"]!r}')
        if s.get("chakra"):
            parts.append(f'"chakra": {s["chakra"]!r}')
        if s.get("bowl_name"):
            parts.append(f'"bowl_name": {s["bowl_name"]!r}')
        if s.get("global_level") is not None:
            parts.append(f'"global_level": {float(s["global_level"]):g}')
        append_pair("global")
        if s.get("bowl_modes"):
            mm = ", ".join(
                "(" + ", ".join(f"{x!r}" if isinstance(x, str) else f"{x:g}"
                                for x in normalise_mode(one)) + ")"
                for one in s["bowl_modes"])
            parts.append(f'"bowl_modes": [{mm}]')
        if s.get("music"):
            parts.append(f'"music": {music_to_portable(s["music"])!r}')
            parts.append(f'"music_level": {s.get("music_level", 0.25):g}')
            append_pair("music")
            if s.get("music_loop", True) is False:
                parts.append('"music_loop": False')
        lines.append("    {" + ", ".join(parts) + "},")
    lines.append("]")
    # The global bed is part of the session: without it a saved session came
    # back without the music it was built around.
    if global_music and global_music.get("music"):
        extra = ""
        if global_music.get("session_envelope") is not None:
            env = checked_envelope(global_music["session_envelope"])
            scope = global_music.get("scope", "session")
            if scope not in ("session", "segments"):
                raise ValueError("Global music scope must be 'segments' or 'session'")
            extra = f', "scope": {scope!r}, "session_envelope": {env!r}'
        lines.append(f'global_music = {{"music": '
                     f'{music_to_portable(global_music["music"])!r}, '
                     f'"music_level": {float(global_music.get("music_level", 0.25)):g}{extra}}}')
    # Crossfade and fades of the render, written only when they are not the
    # defaults, so older readers see an unchanged file.
    if session:
        opts = {k: float(v) for k, v in session.items()
                if k in SESSION_DEFAULTS and v is not None
                and abs(float(v) - SESSION_DEFAULTS[k]) > 1e-9}
        if opts:
            lines.append("session = {" + ", ".join(f'"{k}": {v:g}' for k, v in opts.items()) + "}")
    return "\n".join(lines)


# ======================================================================
#  ENGINE
# ======================================================================
class ToneToolbox:
    def __init__(self, sample_rate=44100, amplitude=0.7):
        if (not np.isfinite(sample_rate) or int(sample_rate) != sample_rate or sample_rate < 1
                or not np.isfinite(amplitude) or amplitude < 0):
            raise ValueError("Require a positive integer sample rate and finite nonnegative amplitude")
        self.sr = int(sample_rate)
        self.amp = float(amplitude)

    def _n(self, d):
        return int(round(self.sr * d))

    def _freq_array(self, value, n):
        if isinstance(value, (tuple, list)):
            return np.linspace(float(value[0]), float(value[1]), n)
        return np.full(n, float(value))

    def _phase(self, freq):
        return 2.0 * np.pi * np.cumsum(freq) / self.sr  # continuous phase

    # ---- tone generators ----
    def binaural(self, carrier, beat, duration):
        n = self._n(duration)
        car, bt = self._freq_array(carrier, n), self._freq_array(beat, n)
        left = np.sin(self._phase(car))
        right = np.sin(self._phase(car + bt))
        return self.amp * np.stack([left, right], axis=1)

    def isochronic(self, carrier, beat, duration, duty=0.5, stereo_phase=0.0):
        """Isochronic pulses, optionally offset between the two channels.

        stereo_phase is a fraction of one beat period (0.5 = 180 degrees). It is
        a SPATIAL effect, not a stronger stimulus: with an offset the pulses
        alternate between the ears and the sound seems to move around or through
        the head. Nothing interferes inside the skull -- a 6 Hz modulation has a
        wavelength of about 57 m, far too long to focus anywhere in a 20 cm head.

        Beware on speakers: at 0.5 the channels are in opposition and a mono
        sum largely cancels them.
        """
        n = self._n(duration)
        car, bt = self._freq_array(carrier, n), self._freq_array(beat, n)
        tone = np.sin(self._phase(car))
        frac = np.mod(np.cumsum(bt) / self.sr, 1.0)

        def _gate(offset):
            f = np.mod(frac + offset, 1.0)
            return np.where(f < duty, np.sin(np.pi * f / duty) ** 2, 0.0)

        left = tone * _gate(0.0)
        if abs(stereo_phase) < 1e-6:
            right = left
        else:
            right = tone * _gate(float(stereo_phase))
        return self.amp * np.stack([left, right], axis=1)

    def monaural(self, carrier, beat, duration):
        n = self._n(duration)
        car, bt = self._freq_array(carrier, n), self._freq_array(beat, n)
        sig = 0.5 * (np.sin(self._phase(car)) + np.sin(self._phase(car + bt)))
        return self.amp * np.stack([sig, sig], axis=1)

    def bowl(self, carrier, beat, duration, strike_s=None, modes=None):
        """Struck singing bowl.

        modes: explicit list of (freq_hz, amp, decay_s, beat_hz) -- a measured
        bowl. Each mode is independent: its own frequency, loudness, decay and
        beat rate, which is what a phone analyser actually shows on a real bowl.

        Without modes, the historic behaviour: partials as RATIOS of `carrier`,
        detuned proportionally by `beat`. Proportional matters -- adding the
        same absolute detune to every partial made the five pairs beat at
        unrelated rates, so asking for 2 Hz produced 14.
        """
        n = self._n(duration)
        t = np.arange(n) / self.sr
        strike = float(strike_s) if strike_s else max(6.0, duration / 4.0)
        out = np.zeros(n)

        # The strike repeats by restarting the ENVELOPE, not by copying the
        # first seconds of signal. Copying froze everything that evolves over
        # the segment -- a beat ramp came out flat because samples past the
        # first strike were a duplicate of the beginning. This also makes the
        # in-memory path agree with the streaming one, which already did it
        # this way.
        longest_env = max((normalise_mode(mm)[2] for mm in modes), default=strike) \
            if modes else strike
        tt = np.mod(t, max(longest_env, 1.0))
        outL = outR = None
        if modes:
            # Per-mode delivery means the bowl can be genuinely stereo: one
            # partial beating binaurally while another beats acoustically. So
            # the two channels are built separately and only collapsed at the
            # end if nothing asked for a difference.
            outL = np.zeros(n)
            outR = np.zeros(n)
            auto_period = max(longest_env, 1.0)
            for mm in modes:
                (f, amp, dec, b0, bdb, deliv, band, rp,
                 duty_m, sph_m, rr_m, rd_m, ss_m, so_m) = normalise_mode(mm)
                explicit = ss_m > 0 or so_m > 0
                period = ss_m if ss_m > 0 else auto_period
                if explicit:
                    env = strike_envelope(t, dec, period, so_m, True, self.sr)
                else:
                    env = np.exp(-tt / max(dec, 0.05))
                # The ramp restarts with each strike: the envelope resets on
                # its period, so the beat does too. Otherwise a long segment
                # spread the ramp over minutes and it vanished.
                bt = mode_beat(mm, duration, self.sr, n, cycle_s=period)
                # Phase from the cumulative frequency, so a ramp is followed
                # instead of being read once at its start value.
                ph = 2.0 * np.pi * np.cumsum(np.full(n, f)) / self.sr
                # Level of the beating partner: 0 dB gives full beating, -20 dB
                # a shimmer. It is the modulation depth of THIS mode.
                gb = 10.0 ** (bdb / 20.0)
                mL = np.zeros(n)
                mR = np.zeros(n)
                if not bool(np.any(bt > 0)):
                    mL = mR = amp * env * np.sin(ph)
                elif deliv == "bina":
                    ph2 = 2.0 * np.pi * np.cumsum(f + bt) / self.sr
                    mL = amp * env * np.sin(ph)
                    mR = amp * env * gb * np.sin(ph2)
                elif deliv == "iso":
                    frac = np.mod(np.cumsum(bt) / self.sr, 1.0)
                    du = min(0.9, max(0.1, duty_m))
                    g1 = np.where(frac < du, np.sin(np.pi * frac / du) ** 2, 0.0)
                    base = amp * env * np.sin(ph)
                    # A gate that never fully closes when beat_dB is below 0:
                    # the tone stays, only the pulsing gets shallower. The two
                    # terms were the wrong way round, which made the curve
                    # V-shaped -- modulation fell to 50% at -6 dB then climbed
                    # back to 100% at -50, so asking for almost no beating gave
                    # the most. (1-gb) is the floor the gate never goes below.
                    mL = base * ((1.0 - gb) + gb * g1)
                    if abs(sph_m) > 1e-6:
                        f2 = np.mod(frac + sph_m, 1.0)
                        g2 = np.where(f2 < du, np.sin(np.pi * f2 / du) ** 2, 0.0)
                        mR = base * ((1.0 - gb) + gb * g2)
                    else:
                        mR = mL
                else:                                   # mono: two tones summed
                    ph2 = 2.0 * np.pi * np.cumsum(f + bt) / self.sr
                    mL = mR = amp * env * (np.sin(ph) + gb * np.sin(ph2))
                # This mode's own slow pan, constant power so the level never
                # dips as the image travels.
                if rr_m > 0 and rd_m > 0:
                    pan = rd_m * np.sin(2.0 * np.pi * (rr_m / 60.0) * t)
                    ang = (pan + 1.0) * (np.pi / 4.0)
                    mL, mR = mL * np.cos(ang), mR * np.sin(ang)
                outL += mL
                outR += mR
            longest = longest_env
        else:
            car = self._freq_array(carrier, n)
            # The detune must follow the beat SAMPLE BY SAMPLE, or a ramp is
            # silently dropped: taking beat[0] alone made the bowl wobble at the
            # starting rate for the whole segment while the panel showed a ramp.
            bt = self._freq_array(beat, n)
            rel = bt / np.maximum(car, 1e-9)
            for ratio, amp in BOWL_PARTIALS:
                f = car * ratio
                tau = strike / (1.0 + 1.4 * (ratio - 1.0))
                env = np.exp(-tt / max(tau, 0.05))
                out += amp * env * np.sin(self._phase(f))
                out += amp * env * np.sin(self._phase(f * (1.0 + rel)))
            longest = strike

        at = min(int(0.004 * self.sr), n)          # audible strike
        if outL is not None:
            if at > 1:
                ramp = np.linspace(0.0, 1.0, at)
                outL[:at] *= ramp
                outR[:at] *= ramp
            peak = max(np.max(np.abs(outL)), np.max(np.abs(outR))) or 1.0
            return self.amp * np.stack([outL / peak, outR / peak], axis=1)
        if at > 1:
            out[:at] *= np.linspace(0.0, 1.0, at)
        out /= (np.max(np.abs(out)) or 1.0)
        sig = self.amp * out
        return np.stack([sig, sig], axis=1)

    # ---- beds ----
    def colored_noise(self, duration, level=0.1, color="pink"):
        n = self._n(duration)
        white = np.random.randn(n)
        if color == "white":
            out = white
        else:
            f = np.fft.rfftfreq(n, 1.0 / self.sr)
            f[0] = f[1] if len(f) > 1 else 1.0
            spec = np.fft.rfft(white)
            spec /= np.sqrt(f) if color == "pink" else f   # pink 1/f, brown 1/f^2
            out = np.fft.irfft(spec, n)
        out /= (np.max(np.abs(out)) or 1.0)
        return np.stack([out, out], axis=1) * level

    def drone(self, duration, root, level=0.2):
        """Harmonic drone (tanpura-style) to mask the bare carrier.
        3 slightly detuned voices per harmonic -> warmth/chorus."""
        n = self._n(duration)
        t = np.arange(n) / self.sr
        out = np.zeros(n)
        amps = [1.0, 0.5, 0.33, 0.25, 0.2]
        for i, h in enumerate((1, 2, 3, 4, 5)):
            f = root * h
            for d in (-0.15, 0.0, 0.15):
                out += amps[i] * np.sin(2.0 * np.pi * (f + d) * t)
        out /= (np.max(np.abs(out)) or 1.0)
        return np.stack([out, out], axis=1) * level

    # ---- envelope / mix ----
    def fade(self, audio, fin=2.0, fout=2.0):
        n = len(audio)
        env = np.ones(n)
        ni, no = min(self._n(fin), n // 2), min(self._n(fout), n // 2)
        if ni:
            env[:ni] = np.linspace(0.0, 1.0, ni)
        if no:
            env[-no:] = np.linspace(1.0, 0.0, no)
        return audio * env[:, None]

    @staticmethod
    def _mix(a, b):
        m = min(len(a), len(b))
        return a[:m] + b[:m]

    @staticmethod
    def _gain(x, g):
        """x times a gain: a float, or one value per sample from x's start
        (a level with a shape, see segment_gain)."""
        if np.ndim(g) == 0:
            return x if float(g) == 1.0 else x * float(g)
        m = min(len(x), len(g))
        return x[:m] * np.asarray(g[:m])[:, None]

    def _global_gain(self, segments, xfade, level, start, m, envelope=None,
                     timeline=None):
        """Level of the GLOBAL music for samples [start, start+m).

        Each segment may set its own "global_level"; the others use the session
        level. At a boundary the level glides over the crossfade, the same way
        the segments themselves blend, so a louder or quieter bed never jumps.
        """
        if envelope is not None:
            offset, total = timeline
            return session_gain(envelope, self.sr, total, offset + start, m)
        lens = [self._n(seg["duration"]) for seg in segments]
        starts, overlaps, _ = self._timeline(lens, self._n(xfade))
        starts, overlaps = np.asarray(starts), np.asarray(overlaps)
        idx = start + np.arange(m)
        k = np.clip(np.searchsorted(starts, idx, side="right") - 1, 0, len(segments) - 1)

        def at(j, positions):
            # Segment j's global level at its own sample positions: constant,
            # or moving along its shape (3.11.2).
            seg = segments[j]
            first = seg.get("global_level")
            first = float(level if first is None else first)
            if seg.get("global_level2") is None:
                return np.full(len(positions), first)
            return level_curve(first, float(seg["global_level2"]),
                               seg.get("global_shape") or "ramp", lens[j], positions,
                               seg.get("global_timing", DEFAULT_TIMING))

        g = np.empty(m)
        for j in np.unique(k):
            sel = k == j
            g[sel] = at(j, idx[sel] - starts[j])
        if overlaps.any():
            frac = (idx - starts[k]) / np.maximum(overlaps[k], 1)
            glide = (overlaps[k] > 0) & (frac < 1.0)
            if glide.any():
                # Across the crossfade, from where the previous segment's level
                # is to where this one's is, as before with constant levels.
                prev, gi = k[glide] - 1, idx[glide]
                gp = np.empty(len(gi))
                for j in np.unique(prev):
                    sel = prev == j
                    gp[sel] = at(j, gi[sel] - starts[j])
                g[glide] = gp + (g[glide] - gp) * frac[glide]
        return g

    def _crossfade_concat(self, parts, xfade):
        nx = self._n(xfade)
        if nx <= 0 or len(parts) == 1:
            return np.concatenate(parts, axis=0)
        out = parts[0]
        _, joins, _ = self._timeline([len(p) for p in parts], nx)
        for nxt, k in zip(parts[1:], joins[1:]):
            if k <= 0:
                out = np.concatenate([out, nxt], axis=0)
                continue
            r = np.linspace(0.0, 1.0, k)[:, None]
            blend = out[-k:] * (1 - r) + nxt[:k] * r
            out = np.concatenate([out[:-k], blend, nxt[k:]], axis=0)
        return out

    # ---- high-level renders ----
    def render(self, mode, carrier, beat, duration, duty=0.5, noise=0.0,
               noise_color="pink", drone=0.0, fade=2.0, music=None, music_level=0.25,
               duck=0.0, tone_level=1.0, stereo_phase=0.0,
               rot_rpm=0.0, rot_depth=1.0,
               level_drone=False, level_noise=False, bowl_modes=None, music_loop=True,
               tone_level2=None, tone_shape=None, music_level2=None, music_shape=None,
               tone_timing=DEFAULT_TIMING, music_timing=DEFAULT_TIMING):
        gen = getattr(self, mode)
        kw = ({"duty": duty, "stereo_phase": stereo_phase}
              if mode == "isochronic" else
              {"modes": bowl_modes} if mode == "bowl" and bowl_modes else {})
        audio = self.fade(gen(carrier, beat, duration, **kw), fade, fade)
        # The beat carries no loudness requirement. Commercial "theta meditation"
        # tracks sit it 18-25 dB UNDER the music, which is why you never hear it
        # as a test tone — the entrainment claim rests on its presence, not its
        # level. Rendering it at full scale is what makes a home-made file sound
        # like an audiometry session instead of music.
        # A second value makes the level move over the render (3.11.2).
        lv = {"tone_level": tone_level, "tone_level2": tone_level2, "tone_shape": tone_shape,
              "music_level": music_level, "music_level2": music_level2,
              "music_shape": music_shape, "tone_timing": tone_timing, "music_timing": music_timing}
        tl = segment_gain(lv, "tone", 1.0, len(audio))
        audio = self._gain(audio, tl)
        tones = audio
        # level_drone / level_noise decide what "Beat level" governs. Both off
        # (historic): only the beat is attenuated while drone and noise keep
        # their own levels -- which is how you end up hearing nothing but the
        # drone, identical in every mode, since the mode changes the beat and
        # not the bed. Switched on, that source follows the beat, so the balance
        # set at 0 dB survives being pushed under the music.
        # Drone and noise follow Beat level independently: the drone is tuned to
        # the carrier and masks the beat directly, the noise is broadband and
        # masks the whole bed, so wanting one to follow and not the other is a
        # real case.
        _bd = tl if level_drone else 1.0
        _bn = tl if level_noise else 1.0
        if drone > 0:
            audio = self._mix(audio, self._gain(self.drone(duration, carrier, drone), _bd))
        if noise > 0:
            audio = self._mix(audio, self._gain(
                self.colored_noise(duration, noise, noise_color), _bn))
        if music is not None and level_peak(lv, "music", 0.25) > 0:
            mm = self._gain(_MusicStream(music, 1.0, self.sr, loop=music_loop).read(len(audio)),
                            segment_gain(lv, "music", 0.25, len(audio)))
            if duck > 0:
                mm = mm * _Ducker(duck, self.sr).gains(tones)
            audio = self._mix(audio, mm)
        # Rotation last, on the finished mix: a global effect like drone and
        # noise, so the image keeps turning across segment boundaries instead
        # of snapping back at each one.
        audio = apply_rotation(audio, self.sr, rot_rpm, rot_depth)
        return audio

    def build_session(self, segments, noise=0.0, noise_color="pink",
                      drone=0.0, fade=3.0, xfade=2.0, music=None, music_level=0.25,
                      duck=0.0, tone_level=1.0, stereo_phase=0.0,
               rot_rpm=0.0, rot_depth=1.0,
               level_drone=False, level_noise=False, global_envelope=None):
        env = checked_envelope(global_envelope) if global_envelope is not None else None
        music_arrays = {}
        for s in segments:
            p = s.get("music")
            if p and p not in music_arrays:
                music_arrays[p] = load_music(p, self.sr)
        parts = []
        _rot_pos = 0                      # running sample count for rotation phase
        for seg in segments:
            gen = getattr(self, seg.get("mode", "binaural"))
            kw = {}
            if seg.get("mode") == "bowl" and seg.get("bowl_modes"):
                kw["modes"] = seg["bowl_modes"]
            if seg.get("mode") == "isochronic":
                if "duty" in seg:
                    kw["duty"] = seg["duty"]
                if seg.get("stereo_phase"):
                    kw["stereo_phase"] = float(seg["stereo_phase"])
            part = gen(seg["carrier"], seg["beat"], seg["duration"], **kw)
            _n = len(part)
            _tl = segment_gain(seg, "tone", tone_level, _n)
            part = self._gain(part, _tl)
            # Drone and noise are the segment's own now, like everything else on
            # the left panel. The drone follows THIS segment's carrier instead
            # of the first segment's, which is what it should always have done.
            _pdur = len(part) / self.sr
            _bd = _tl if seg.get("level_drone", level_drone) else 1.0
            _bn = _tl if seg.get("level_noise", level_noise) else 1.0
            _dr = float(seg.get("drone", drone))
            if _dr > 0:
                part = self._mix(part, self._gain(self.drone(_pdur, seg["carrier"], _dr), _bd))
            _nz = float(seg.get("noise", noise))
            if _nz > 0:
                part = self._mix(part, self._gain(self.colored_noise(
                    _pdur, _nz, seg.get("noise_color", noise_color)), _bn))
            _dk = float(seg.get("duck", duck))
            arr = music_arrays.get(seg.get("music"))
            if arr is not None:                       # this segment's own music
                mm = self._gain(
                    _MusicStream(arr, 1.0, self.sr,
                                 loop=seg.get("music_loop", True)).read(len(part)),
                    segment_gain(seg, "music", 0.25, _n))
                if _dk > 0:
                    mm = mm * _Ducker(_dk, self.sr).gains(part)
                part = part + mm
            # Rotation belongs to the segment, like every other left-panel
            # control. The phase is carried across segments so two consecutive
            # parts at the same speed keep turning smoothly instead of snapping
            # back to centre at the join.
            _rr = float(seg.get("rot_rpm", rot_rpm))
            _rd = float(seg.get("rot_depth", rot_depth))
            if _rr > 0 and _rd > 0:
                part = apply_rotation(part, self.sr, _rr, _rd,
                                      phase0=2 * np.pi * (_rr / 60.0)
                                      * (_rot_pos / self.sr))
            _rot_pos += len(part)
            parts.append(part)
        full = self._crossfade_concat(parts, xfade)
        dur = len(full) / self.sr
        tones = full
        # Drone and noise were applied here, once, over the whole session; they
        # are per segment now (see the loop above). Only the global music bed
        # remains a session-wide layer.
        if music is not None:
            check_envelope_length(env, len(full), self.sr)
            mm = (_MusicStream(music, 1.0, self.sr).read(len(full))
                  * self._global_gain(segments, xfade, music_level, 0,
                                      len(full), env, (0, len(full)))[:, None])
            if duck > 0:
                mm = mm * _Ducker(duck, self.sr).gains(tones)
            full = self._mix(full, mm)
        return self.fade(full, fade, fade)

    def write_wav(self, audio, path, peak=0.9):
        # Only attenuate if the mix would clip. Normalising to peak rescales the
        # whole file, which silently undoes Beat level: a beat set 22 dB under
        # the music came back out at the original balance. The mix is already
        # what the user asked for; the only legitimate reason to touch it is to
        # keep it inside full scale.
        m = float(np.max(np.abs(audio)))
        if m > peak:
            print(f"   [*] Peak {20 * math.log10(m):+.1f} dBFS -> attenuated to "
                  f"{20 * math.log10(peak):+.1f} dBFS to avoid clipping")
            audio = audio * (peak / m)
        data = (audio * 32767.0).astype(np.int16)
        with wave.open(path, "w") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(self.sr)
            w.writeframes(data.tobytes())
        return path

    # ==================================================================
    #  STREAMING RENDER (constant memory - sessions of several hours)
    # ==================================================================
    BLOCK = 65536            # ~1.5 s per block at 44.1 kHz

    def _seg_stream(self, seg, block=None):
        """Yield stereo float blocks for ONE segment with continuous phase.
        Same math as the in-memory generators, but stateful per block."""
        block = block or self.BLOCK
        mode = seg.get("mode", "binaural")
        n = self._n(seg["duration"])
        carrier, beat = seg["carrier"], seg["beat"]
        duty = float(seg.get("duty", 0.5))
        sph = float(seg.get("stereo_phase", 0.0))
        two_pi = 2.0 * np.pi

        def freqs(value, i0, i1):
            # slice of the whole-segment linear ramp (or constant)
            if isinstance(value, (tuple, list)):
                a, b = float(value[0]), float(value[1])
                if n > 1:
                    idx = np.arange(i0, i1)
                    return a + (b - a) * idx / (n - 1)
                return np.full(i1 - i0, a)
            return np.full(i1 - i0, float(value))

        if mode == "bowl":
            # This path had BOWL_PARTIALS hard-coded and no envelope, so an
            # export ignored both the measured modes and the strike decay that
            # the preview had -- the same "option added on one path only" trap
            # that already cost tone_level and the peak normalisation.
            bmodes = seg.get("bowl_modes")
            t0 = 0
            if bmodes:
                nm = [normalise_mode(mm) for mm in bmodes]
                ph = np.zeros(2 * len(nm))
                longest = max(mm[2] for mm in nm)
                auto_period = max(longest, 1.0)
                expl = [(mm[12] > 0 or mm[13] > 0) for mm in nm]
                per = [(mm[12] if mm[12] > 0 else auto_period) for mm in nm]
                # Overlapping explicit strikes ring louder than one strike; the
                # headroom accounts for it so the stream can never clip. With
                # automatic strikes every gain is 1 and this is the old formula.
                norm = 1.0 / (2.0 * max(sum(mm[1] * strike_gain(mm[2], per[j], expl[j])
                                            for j, mm in enumerate(nm)), 1e-9))
                # Beat curves are computed over the WHOLE segment then sliced,
                # so a ramp is continuous across blocks instead of restarting.
                curves = [mode_beat(mm, seg["duration"], self.sr, n,
                                    cycle_s=per[j]) for j, mm in enumerate(bmodes)]
                gate_acc = np.zeros(len(nm))
                for i0 in range(0, n, block):
                    i1 = min(n, i0 + block)
                    ln = i1 - i0
                    tabs_b = (t0 + np.arange(ln)) / self.sr
                    tt = np.mod(tabs_b, max(longest, 1.0))
                    oL = np.zeros(ln)
                    oR = np.zeros(ln)
                    for j, (f, amp, dec, b0, bdb, deliv, band, rp,
                            duty_m, sph_m, rr_m, rd_m, ss_m, so_m) in enumerate(nm):
                        if expl[j]:
                            env = strike_envelope(tabs_b, dec, per[j], so_m,
                                                  True, self.sr)
                        else:
                            env = np.exp(-tt / max(dec, 0.05))
                        bt = curves[j][i0:i1]
                        p1 = ph[2 * j] + two_pi * f * np.arange(1, ln + 1) / self.sr
                        ph[2 * j] = p1[-1] % two_pi
                        s1 = amp * env * np.sin(p1)
                        if not np.any(bt > 0):
                            oL += s1
                            oR += s1
                            continue
                        gb = 10.0 ** (bdb / 20.0)
                        if deliv == "iso":
                            frac = np.mod(gate_acc[j] + np.cumsum(bt) / self.sr, 1.0)
                            gate_acc[j] = (gate_acc[j] + np.sum(bt) / self.sr) % 1.0
                            du = min(0.9, max(0.1, duty_m))
                            g = np.where(frac < du,
                                         np.sin(np.pi * frac / du) ** 2, 0.0)
                            gl = s1 * ((1.0 - gb) + gb * g)
                            if abs(sph_m) > 1e-6:
                                f2 = np.mod(frac + sph_m, 1.0)
                                g2 = np.where(f2 < du,
                                              np.sin(np.pi * f2 / du) ** 2, 0.0)
                                gr = s1 * ((1.0 - gb) + gb * g2)
                            else:
                                gr = gl
                            mL, mR = gl, gr
                        else:
                            p2 = ph[2 * j + 1] + two_pi * np.cumsum(f + bt) / self.sr
                            ph[2 * j + 1] = p2[-1] % two_pi
                            s2 = amp * env * gb * np.sin(p2)
                            if deliv == "bina":
                                mL, mR = s1, s2
                            else:
                                mL = mR = s1 + s2
                        if rr_m > 0 and rd_m > 0:
                            tabs = (t0 + np.arange(ln)) / self.sr
                            pan = rd_m * np.sin(2.0 * np.pi * (rr_m / 60.0) * tabs)
                            ang = (pan + 1.0) * (np.pi / 4.0)
                            mL, mR = mL * np.cos(ang), mR * np.sin(ang)
                        oL += mL
                        oR += mR
                    t0 += ln
                    yield self.amp * norm * np.stack([oL, oR], axis=1)
                return
            nppart = len(BOWL_PARTIALS)
            ph = np.zeros(2 * nppart)
            norm = 1.0 / (2.0 * sum(a for _, a in BOWL_PARTIALS))
            strike = max(6.0, seg["duration"] / 4.0)
            rel = float(beat[0] if isinstance(beat, tuple) else beat) / max(float(
                carrier[0] if isinstance(carrier, tuple) else carrier), 1e-9)
            for i0 in range(0, n, block):
                i1 = min(n, i0 + block)
                car = freqs(carrier, i0, i1)
                tt = np.mod((t0 + np.arange(i1 - i0)) / self.sr, strike)
                out = np.zeros(i1 - i0)
                for j, (ratio, amp) in enumerate(BOWL_PARTIALS):
                    tau = strike / (1.0 + 1.4 * (ratio - 1.0))
                    env = np.exp(-tt / max(tau, 0.05))
                    p1 = ph[2 * j] + two_pi * np.cumsum(car * ratio) / self.sr
                    p2 = ph[2 * j + 1] + two_pi * np.cumsum(car * ratio * (1.0 + rel)) / self.sr
                    ph[2 * j] = p1[-1] % two_pi
                    ph[2 * j + 1] = p2[-1] % two_pi
                    out += amp * env * (np.sin(p1) + np.sin(p2))
                t0 += (i1 - i0)
                sig = self.amp * out * norm
                yield np.stack([sig, sig], axis=1)
            return

        ph1 = ph2 = 0.0
        cyc = 0.0                                   # isochronic gate cycle accumulator
        for i0 in range(0, n, block):
            i1 = min(n, i0 + block)
            car = freqs(carrier, i0, i1)
            bt = freqs(beat, i0, i1)
            if mode == "binaural":
                p1 = ph1 + two_pi * np.cumsum(car) / self.sr
                p2 = ph2 + two_pi * np.cumsum(car + bt) / self.sr
                ph1, ph2 = p1[-1] % two_pi, p2[-1] % two_pi
                yield self.amp * np.stack([np.sin(p1), np.sin(p2)], axis=1)
            elif mode == "monaural":
                p1 = ph1 + two_pi * np.cumsum(car) / self.sr
                p2 = ph2 + two_pi * np.cumsum(car + bt) / self.sr
                ph1, ph2 = p1[-1] % two_pi, p2[-1] % two_pi
                sig = self.amp * 0.5 * (np.sin(p1) + np.sin(p2))
                yield np.stack([sig, sig], axis=1)
            else:                                   # isochronic
                p1 = ph1 + two_pi * np.cumsum(car) / self.sr
                ph1 = p1[-1] % two_pi
                frac = np.mod(cyc + np.cumsum(bt) / self.sr, 1.0)
                cyc = (cyc + np.sum(bt) / self.sr) % 1.0
                gate = np.where(frac < duty, np.sin(np.pi * frac / duty) ** 2, 0.0)
                tone = self.amp * np.sin(p1)
                if abs(sph) > 1e-6:
                    # Offset gate on the right channel: the pulses alternate
                    # between the ears and the sound seems to move. Spatial
                    # effect only -- see isochronic() for why nothing focuses
                    # inside the head.
                    f2 = np.mod(frac + sph, 1.0)
                    g2 = np.where(f2 < duty, np.sin(np.pi * f2 / duty) ** 2, 0.0)
                    yield np.stack([tone * gate, tone * g2], axis=1)
                    continue
                sig = tone * gate
                yield np.stack([sig, sig], axis=1)

    class _Reader:
        """Buffered reader over a block generator: .read(m) returns exactly m
        samples (fewer only at end of stream)."""
        def __init__(self, gen):
            self.gen, self.buf = gen, np.empty((0, 2))

        def read(self, m):
            while len(self.buf) < m:
                try:
                    nxt = next(self.gen)
                except StopIteration:
                    break
                self.buf = np.concatenate([self.buf, nxt]) if len(self.buf) else nxt
            out, self.buf = self.buf[:m], self.buf[m:]
            return out

    class _DroneStream:
        """Continuous-phase harmonic drone served in arbitrary chunk sizes."""
        def __init__(self, root, level, sr):
            self.sr, self.level = sr, level
            self.f, self.a = [], []
            amps = [1.0, 0.5, 0.33, 0.25, 0.2]
            for i, h in enumerate((1, 2, 3, 4, 5)):
                for d in (-0.15, 0.0, 0.15):
                    self.f.append(root * h + d)
                    self.a.append(amps[i])
            self.f = np.array(self.f)
            self.a = np.array(self.a)
            self.ph = np.zeros(len(self.f))
            self.norm = 1.0 / np.sum(self.a)

        def read(self, m):
            t = np.arange(1, m + 1) / self.sr
            p = self.ph[:, None] + 2.0 * np.pi * self.f[:, None] * t[None, :]
            self.ph = p[:, -1] % (2.0 * np.pi)
            out = (self.a[:, None] * np.sin(p)).sum(axis=0) * self.norm * self.level
            return np.stack([out, out], axis=1)

    class _NoiseStream:
        """Colored noise served in chunks; successive FFT-shaped blocks are
        joined with a short crossfade (inaudible for noise)."""
        def __init__(self, level, color, sr, block=1 << 17, xf=4096):
            self.level, self.color, self.sr = level, color, sr
            self.block, self.xf = block, xf
            self.buf = np.empty(0)
            self.tail = None

        def _make(self):
            n = self.block
            white = np.random.randn(n)
            if self.color == "white":
                out = white
            else:
                f = np.fft.rfftfreq(n, 1.0 / self.sr)
                f[0] = f[1] if len(f) > 1 else 1.0
                spec = np.fft.rfft(white)
                spec /= np.sqrt(f) if self.color == "pink" else f
                out = np.fft.irfft(spec, n)
            out /= (np.max(np.abs(out)) or 1.0)
            if self.tail is not None:                 # stitch with previous block
                r = np.linspace(0.0, 1.0, self.xf)
                out[:self.xf] = self.tail * (1 - r) + out[:self.xf] * r
            self.tail = out[-self.xf:].copy()
            return out[:-self.xf]                     # keep tail for next stitch

        def read(self, m):
            while len(self.buf) < m:
                self.buf = np.concatenate([self.buf, self._make()])
            out, self.buf = self.buf[:m], self.buf[m:]
            s = out * self.level
            return np.stack([s, s], axis=1)

    @staticmethod
    def _timeline(lens, nx):
        """Start and incoming overlap of each segment, plus the actual mixed length."""
        starts, overlaps, end = [], [], 0
        for i, n in enumerate(lens):
            join = min(nx, lens[i-1] - overlaps[-1], n) if i else 0
            starts.append(end - join)
            overlaps.append(join)
            end += n - join
        return starts, overlaps, end

    def _session_layout(self, lens, nx):
        starts, _, total = self._timeline(lens, nx)
        return [b-a for a, b in zip(starts, starts[1:] + [total])], total

    def _seg_stream_ex(self, seg, block, music_arrays, duck_depth):
        """Segment tone stream, plus the segment's own music (looped) if any,
        ducked by the tones. Mixing before the session crossfade means two
        segments' musics blend naturally at the boundary."""
        base = self._seg_stream(seg, block)
        # The segment's beat level must be applied HERE too. The streaming path
        # (used by long exports) never received it, so a session saved this way
        # came out with every beat at full scale while the preview was correct.
        # With a second value it moves over the segment: the gain is taken per
        # block at the block's own position in the segment (3.11.2).
        n_seg = self._n(seg["duration"])
        pos = 0
        # Rotation phase advances with the samples already emitted FOR THIS
        # segment, so the image turns smoothly instead of restarting at each
        # block boundary.
        rr = float(seg.get("rot_rpm", 0.0))
        rd = float(seg.get("rot_depth", 1.0))
        rot_n = 0
        # This segment's own drone and noise, streamed alongside its tones. The
        # drone is tuned to THIS segment's carrier.
        sdr = (self._DroneStream(seg["carrier"], float(seg["drone"]), self.sr)
               if float(seg.get("drone", 0.0)) > 0 else None)
        snz = (self._NoiseStream(float(seg["noise"]),
                                 seg.get("noise_color", "pink"), self.sr)
               if float(seg.get("noise", 0.0)) > 0 else None)
        sdk = float(seg.get("duck", duck_depth))
        path = seg.get("music")
        arr = music_arrays.get(path) if path else None
        if arr is None:
            for tones in base:
                tl = segment_gain(seg, "tone", 1.0, n_seg, pos, len(tones))
                pos += len(tones)
                tones = self._gain(tones, tl)
                out = tones
                if sdr is not None:
                    out = out + self._gain(sdr.read(len(out)),
                                           tl if seg.get("level_drone") else 1.0)
                if snz is not None:
                    out = out + self._gain(snz.read(len(out)),
                                           tl if seg.get("level_noise") else 1.0)
                if rr > 0 and rd > 0:
                    out = apply_rotation(out, self.sr, rr, rd,
                                         phase0=2 * np.pi * (rr / 60.0)
                                         * (rot_n / self.sr))
                rot_n += len(out)
                yield out
            return
        mus = _MusicStream(arr, 1.0, self.sr, loop=seg.get("music_loop", True))
        duck = _Ducker(sdk, self.sr) if sdk > 0 else None
        for tones in base:
            n_b = len(tones)
            tl = segment_gain(seg, "tone", 1.0, n_seg, pos, n_b)
            ml = segment_gain(seg, "music", 0.25, n_seg, pos, n_b)
            pos += n_b
            tones = self._gain(tones, tl)
            if sdr is not None:
                tones = tones + self._gain(sdr.read(len(tones)),
                                           tl if seg.get("level_drone") else 1.0)
            if snz is not None:
                tones = tones + self._gain(snz.read(len(tones)),
                                           tl if seg.get("level_noise") else 1.0)
            m = self._gain(mus.read(len(tones)), ml)
            if duck is not None:
                m = m * duck.gains(tones)
            out = tones + m
            if rr > 0 and rd > 0:
                out = apply_rotation(out, self.sr, rr, rd,
                                     phase0=2 * np.pi * (rr / 60.0)
                                     * (rot_n / self.sr))
            rot_n += len(out)
            yield out

    def _session_blocks(self, segments, xfade, block=None, seg_gen=None):
        """Yield the crossfaded session tone stream, block by block."""
        block = block or self.BLOCK
        if seg_gen is None:
            seg_gen = lambda seg: self._seg_stream(seg, block)
        nx = self._n(xfade)
        lens = [self._n(seg["duration"]) for seg in segments]
        _, joins, _ = self._timeline(lens, nx)
        tail = None
        for k, seg in enumerate(segments):
            n = lens[k]
            rd = self._Reader(seg_gen(seg))
            pos = 0
            if joins[k]:
                head = rd.read(joins[k])
                pos += len(head)
                m = min(len(tail) if tail is not None else 0, len(head))
                if m:
                    r = np.linspace(0.0, 1.0, m)[:, None]
                    yield tail[:m] * (1 - r) + head[:m] * r
                if len(head) > m:
                    yield head[m:]
            keep = joins[k+1] if k+1 < len(joins) else 0
            stop = max(pos, n - keep)
            while pos < stop:
                chunk = rd.read(min(block, stop - pos))
                if not len(chunk):
                    break
                pos += len(chunk)
                yield chunk
            tail = rd.read(n - pos) if keep else None

    def stream_session(self, segments, path, noise=0.0, noise_color="pink",
                       drone=0.0, fade=3.0, xfade=2.0, music=None, music_level=0.25,
                       duck=0.0, progress=None, cancel=None, block=None,
                       rot_rpm=0.0, rot_depth=1.0,
                       level_drone=False, level_noise=False, global_envelope=None,
                       global_window=None):
        """Stream a whole session straight to a 16-bit WAV file.
        Constant memory: hours-long sessions are fine. progress(done, total)
        is called per block; cancel is a threading.Event to abort.
        music: optional stereo float array (loop-mixed under the tones);
        duck: 0..0.9, dips any music when the tones are loud;
        segments may carry their own {"music": path, "music_level": x}."""
        if not segments:
            raise ValueError("empty session")
        if not all(np.isfinite(v) and v >= 0 for v in (noise, drone, fade, xfade, music_level)):
            raise ValueError("Levels, fades and crossfades must be finite and nonnegative")
        if not np.isfinite(duck) or not 0 <= duck <= .9:
            raise ValueError("duck must be in [0, .9]")
        defaults = dict(noise=noise, noise_color=noise_color, drone=drone,
                        duck=duck, rot_rpm=rot_rpm, rot_depth=rot_depth,
                        level_drone=level_drone, level_noise=level_noise)
        segments = [validate_segment(dict(defaults, **s)) for s in segments]
        for s in segments:
            beats = s['beat'] if isinstance(s['beat'], tuple) else (s['beat'],)
            upper = s['carrier'] + max(beats)  # conservative for all delivery modes
            if upper >= self.sr / 2 or self._n(s['duration']) < 1:
                raise ValueError("Segment frequency exceeds Nyquist or duration is shorter than one sample")
        block = self.BLOCK if block is None else block
        if not isinstance(block, int) or block <= 0:
            raise ValueError("block must be a positive integer")
        nx = self._n(xfade)
        lens = [self._n(s["duration"]) for s in segments]
        _, total = self._session_layout(lens, nx)
        env = checked_envelope(global_envelope) if global_envelope is not None else None
        offset, env_total = global_window if global_window is not None else (0, total)
        if offset < 0 or env_total <= 0:
            raise ValueError("Invalid position or length for the global music timeline")
        check_envelope_length(env, env_total, self.sr)
        nf = min(self._n(fade), total // 2)
        # load per-segment musics once (path -> array), reused across segments
        music_arrays = {}
        seg_mlev = 0.0
        for s in segments:
            p = s.get("music")
            if p:
                if p not in music_arrays:
                    music_arrays[p] = load_music(p, self.sr)
                seg_mlev = max(seg_mlev, float(s.get("music_level", 0.25)))
        # fixed, clip-safe gain (streaming cannot normalize after the fact)
        # Highest values, second levels included: a level that rises during
        # its segment needs the headroom of its peak (3.11.2).
        mlev = (max([music_level] + [float(s.get(k, 0.0) or 0.0) for s in segments
                                     for k in ("global_level", "global_level2")])
                if music is not None else 0.0)
        if env is not None:
            mlev = max(env["level"], env.get("level2", 0.0))
        bound = 0.0
        for s in segments:
            tl = level_peak(s, "tone", 1.0)
            local = (self.amp * tl
                     + s.get('drone', 0) * (tl if s.get('level_drone') else 1)
                     + s.get('noise', 0) * (tl if s.get('level_noise') else 1))
            if s.get('music'):
                local += level_peak(s, "music", .25) * float(np.max(np.abs(music_arrays[s['music']])))
            bound = max(bound, local)
        if music is not None:
            music = np.asarray(music, dtype=float)
            if music.ndim != 2 or music.shape[1] != 2 or not music.size or not np.isfinite(music).all():
                raise ValueError("Global music must be finite, nonempty stereo frames")
            bound += mlev * float(np.max(np.abs(music)))
        gain = min(1.0, 0.9 / max(bound, 1e-9))
        # Drone and noise are per segment now; nothing global left but the bed.
        dr = nz = None
        mus = _MusicStream(music, 1.0, self.sr) if music is not None else None
        if mus is not None:
            mus.pos = offset % mus.n
        gduck = _Ducker(duck, self.sr) if (duck > 0 and mus is not None) else None
        # Always use the per-segment generator now: it carries drone, noise,
        # ducking and rotation, not just music, so it must run even when no
        # segment has a file attached.
        seg_gen = lambda seg: self._seg_stream_ex(seg, block, music_arrays, duck)
        written = 0
        try:
            with wave.open(path, "w") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(self.sr)
                for chunk in self._session_blocks(segments, xfade, block, seg_gen=seg_gen):
                    if cancel is not None and cancel.is_set():
                        raise KeyboardInterrupt
                    m = len(chunk)
                    tones = chunk                      # sidechain source for ducking
                    if dr is not None:
                        chunk = chunk + dr.read(m)
                    if nz is not None:
                        chunk = chunk + nz.read(m)
                    if mus is not None:
                        mm = mus.read(m) * self._global_gain(
                            segments, xfade, music_level, written, m, env,
                            (offset, env_total))[:, None]
                        if gduck is not None:
                            mm = mm * gduck.gains(tones)
                        chunk = chunk + mm
                    # Rotation with CONTINUOUS phase: the angle is derived from
                    # the absolute sample position, not from the start of the
                    # block, otherwise the image would jump back at every block
                    # boundary.
                    # Rotation is per segment now, applied inside _seg_stream_ex
                    # where the segment is known; nothing to do on the global
                    # mix here.
                    # global fade in/out by absolute position
                    if nf:
                        idx = np.arange(written, written + m)
                        master_fade = np.ones(m)
                        lo = idx < nf
                        if lo.any():
                            master_fade[lo] = idx[lo] / nf
                        hi = idx > (total - nf)
                        if hi.any():
                            master_fade[hi] = np.maximum(0.0, (total - idx[hi]) / nf)
                        chunk = chunk * master_fade[:, None]
                    if not np.isfinite(chunk).all():
                        raise ValueError("Non-finite samples in session mix")
                    data = chunk * gain
                    if np.max(np.abs(data), initial=0) > 1.0:
                        raise ValueError("Mix exceeded its headroom; export aborted instead of clipping")
                    w.writeframes((data * 32767.0).astype(np.int16).tobytes())
                    written += m
                    if progress is not None:
                        progress(written, total)
        except KeyboardInterrupt:
            try:
                os.remove(path)
            except OSError:
                pass
            return None
        return path



def apply_rotation(audio, sr, rpm=0.0, depth=1.0, phase0=0.0):
    """Slowly pan the stereo image around the head.

    Unlike the isochronic stereo offset (which shifts the PULSES between the
    ears and only exists in that mode), this is a plain pan and works on any
    material. Constant-power law (cos/sin): the two gains always satisfy
    gl^2 + gr^2 = 1, so the loudness never dips as the image travels -- a
    linear pan would lose 3 dB in the middle and pulse audibly at slow speeds.

    rpm   : turns per minute (0.5-6 is the useful range; 3 = one turn / 20 s)
    depth : 0..1, how far off-centre the image goes (1 = hard left/right)
    Returns audio unchanged when rpm or depth is 0.
    """
    if audio is None or rpm <= 0 or depth <= 0:
        return audio
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        a = np.stack([a, a], axis=1)
    n = len(a)
    t = np.arange(n, dtype=np.float64) / sr
    p = float(np.clip(depth, 0.0, 1.0)) * np.sin(2 * np.pi * (rpm / 60.0) * t + phase0)
    ang = (p + 1.0) * (np.pi / 4.0)
    gl = np.cos(ang).astype(np.float32)
    gr = np.sin(ang).astype(np.float32)
    out = np.empty_like(a)
    out[:, 0] = a[:, 0] * gl
    out[:, 1] = a[:, 1] * gr
    return out


def convert_audio(src_wav, dst):
    """Convert a WAV to the format implied by dst's extension, via ffmpeg."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("Exporting to this format needs ffmpeg installed.")
    subprocess.run([exe, "-y", "-i", src_wav, dst], capture_output=True, check=True)
    return dst


def load_music(path, sr=44100):
    """Load a music file (any format) as a stereo float array at sr.
    Order: soundfile (WAV/FLAC/OGG/AIFF...) -> ffmpeg (mp3/m4a/anything)."""
    try:
        import soundfile as sf
        a, fr = sf.read(path, always_2d=True, dtype="float64")
    except Exception:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("To load this format, install 'soundfile' or ffmpeg.")
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            subprocess.run([exe, "-y", "-i", path, "-ac", "2", "-ar", str(sr),
                            "-c:a", "pcm_s16le", tmp], capture_output=True, check=True)
            with wave.open(tmp, "rb") as w:
                fr = w.getframerate()
                raw = w.readframes(w.getnframes())
            a = np.frombuffer(raw, dtype="<i2").astype(np.float64).reshape(-1, 2) / 32768.0
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    if a.ndim == 1:
        a = np.stack([a, a], axis=1)
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    if fr != sr:                                    # linear resample
        t = np.linspace(0, len(a) / fr, int(len(a) / fr * sr), endpoint=False)
        xp = np.arange(len(a)) / fr
        a = np.stack([np.interp(t, xp, a[:, 0]), np.interp(t, xp, a[:, 1])], axis=1)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("Music file is empty or non-finite")
    peak = np.max(np.abs(a)) or 1.0
    return (a / peak).astype(np.float64)            # normalized stereo


class _MusicStream:
    """Serve a stereo music buffer in arbitrary chunks, looped seamlessly.

    loop=False plays it once and then gives silence: a spoken phrase in a
    segment longer than the file must not start again before the segment ends."""
    def __init__(self, audio, level, sr, xfade=0.05, loop=True):
        # A COPY: the loop seam is blended in place below, and a view would
        # rewrite the caller's array -- every Play session used to blend the
        # stored global music a little more at its start.
        self.a = np.array(audio, dtype=np.float64, copy=True)
        if (self.a.ndim != 2 or self.a.shape[1] != 2 or not self.a.size
                or not np.isfinite(self.a).all() or not np.isfinite(level) or level < 0):
            raise ValueError("Music stream needs finite, nonempty stereo audio and a nonnegative level")
        self.level, self.pos, self.n = level, 0, len(self.a)
        self.loop = bool(loop)
        nx = min(int(xfade * sr), self.n // 4) if self.loop else 0
        if nx > 0 and self.n > 2 * nx:              # pre-blend the loop seam once
            r = np.linspace(0.0, 1.0, nx)[:, None]
            head = self.a[:nx].copy()
            self.a[:nx] = self.a[-nx:] * (1 - r) + head * r
            self.a = self.a[:-nx]
            self.n = len(self.a)

    def read(self, m):
        out = np.empty((m, 2))
        i = 0
        if not self.loop:
            take = max(0, min(m, self.n - self.pos))
            out[:take] = self.a[self.pos:self.pos + take]
            out[take:] = 0.0
            self.pos += take
            return out * self.level
        while i < m:
            take = min(m - i, self.n - self.pos)
            out[i:i + take] = self.a[self.pos:self.pos + take]
            self.pos = (self.pos + take) % self.n
            i += take
        return out * self.level


class _Ducker:
    """Sidechain gain: dips the music when the tones are loud. RMS is measured
    per small window then smoothed with a slow one-pole (tau ~0.35 s) so pulsed
    modes (isochronic) breathe instead of pumping. Stateful across blocks."""
    def __init__(self, depth, sr, ref=0.5, win=1024, tau=0.35):
        self.depth = min(0.9, max(0.0, depth))
        self.ref, self.win = ref, win
        self.alpha = 1.0 - np.exp(-win / (sr * tau))
        self.env = 0.0

    def gains(self, tones):
        """Return an (n,1) gain curve in [1-depth, 1] following the tone level."""
        n = len(tones)
        if self.depth <= 0.0 or n == 0:
            return 1.0
        mono = np.abs(tones[:, 0]) if tones.ndim == 2 else np.abs(tones)
        nw = int(np.ceil(n / self.win))
        g = np.empty(nw)
        for k in range(nw):
            w = mono[k * self.win:(k + 1) * self.win]
            r = float(np.sqrt(np.mean(w * w))) if len(w) else 0.0
            self.env += self.alpha * (r - self.env)
            g[k] = 1.0 - self.depth * min(1.0, self.env / self.ref)
        x = np.arange(nw) * self.win + self.win * 0.5
        return np.interp(np.arange(n), x, g)[:, None]


# ======================================================================
#  INTERFACE
# ======================================================================
class BrainwaveStudio:
    SR = 44100

    def __init__(self, root):
        self.root = root
        self.tb = ToneToolbox(self.SR)
        self.segments = []
        self.audio_ok = self._init_audio()
        # `root` may be a Tk window (standalone) or a notebook tab (embedded in
        # XTTS Voice Studio). Window-only calls are skipped in the second case;
        # everything else — Frame, Toplevel, after — works on both.
        if isinstance(root, (tk.Tk, tk.Toplevel)):
            root.title("Brainwave Studio")
            root.resizable(False, False)
        self._build()

    def _init_audio(self):
        if not _HAS_PYGAME:
            self.audio_err = "pygame is not installed"
            return False
        # WSLg (Windows/WSL): route SDL to the WSLg PulseAudio server automatically
        if os.path.exists("/mnt/wslg/PulseServer"):
            os.environ.setdefault("SDL_AUDIODRIVER", "pulseaudio")
            os.environ.setdefault("PULSE_SERVER", "unix:/mnt/wslg/PulseServer")
        try:
            pygame.mixer.quit()
            pygame.mixer.init(frequency=self.SR, size=-16, channels=2)
            self.audio_err = ""
            return True
        except Exception as e:
            self.audio_err = str(e)
            return False

    def _need_audio(self):
        """Ensure audio is available; retry once, else explain instead of staying mute."""
        if self.audio_ok:
            return True
        self.audio_ok = self._init_audio()      # a device may have appeared since launch
        if self.audio_ok:
            self.status.set("Audio ready.")
            return True
        messagebox.showinfo(
            "No audio",
            "Audio preview unavailable: " + (self.audio_err or "unknown reason") +
            "\n\nFor preview:  pip install pygame\n"
            "Export / Generate audio still work without it.")
        return False

    # ---------------- build ----------------
    def _build(self):
        # The panel is wider and taller than a laptop screen once every control
        # is on it, and as a notebook tab it cannot be resized freely. Wrapping
        # the whole thing in a scrollable canvas means nothing is ever out of
        # reach -- previously the lower rows and the right-hand columns simply
        # could not be seen on a small display.
        outer = ttk.Frame(self.root)
        outer.grid(row=0, column=0, sticky="nsew")
        try:
            self.root.grid_rowconfigure(0, weight=1)
            self.root.grid_columnconfigure(0, weight=1)
        except Exception:
            pass
        outer.grid_rowconfigure(0, weight=1)
        outer.grid_columnconfigure(0, weight=1)
        _cv = tk.Canvas(outer, highlightthickness=0)
        _vs = ttk.Scrollbar(outer, orient="vertical", command=_cv.yview)
        _hs = ttk.Scrollbar(outer, orient="horizontal", command=_cv.xview)
        _cv.configure(yscrollcommand=_vs.set, xscrollcommand=_hs.set)
        _cv.grid(row=0, column=0, sticky="nsew")
        _vs.grid(row=0, column=1, sticky="ns")
        _hs.grid(row=1, column=0, sticky="ew")

        cont = ttk.Frame(_cv, padding=10)
        _cv.create_window((0, 0), window=cont, anchor="nw")

        def _fit(_e=None):
            _cv.configure(scrollregion=_cv.bbox("all"))
            # Ask for a window no larger than the content, so the panel does not
            # open with acres of empty canvas around it.
            try:
                w = min(cont.winfo_reqwidth() + 24, 1400)
                h = min(cont.winfo_reqheight() + 24, 900)
                _cv.configure(width=w, height=h)
            except Exception:
                pass
        cont.bind("<Configure>", _fit)

        def _wheel(e):
            _cv.yview_scroll(-1 if e.num == 4 or e.delta > 0 else 1, "units")
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            _cv.bind_all(seq, _wheel)
        left = ttk.Frame(cont)
        left.grid(row=0, column=0, sticky="n")
        right = ttk.LabelFrame(cont, text="Session (segments)", padding=8)
        right.grid(row=0, column=1, sticky="n", padx=(12, 0))
        self._build_controls(left)
        self._build_session(right)
        # Traces are registered HERE, after _build_controls created the
        # variables: attaching them earlier raises NameError on the first fire.
        for _v in (self.mode, self.carrier, self.beat, self.duration):
            _v.trace_add('write', self._update_advice)

        self.status = tk.StringVar()
        ttk.Label(cont, textvariable=self.status, foreground="#555").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))

        # Live plausibility line: says when the current settings cannot produce
        # the effect they claim, before minutes are spent rendering them.
        self.advice = tk.StringVar()
        self.advice_lbl = tk.Label(cont, textvariable=self.advice, justify="left",
                                   anchor="w", wraplength=980,
                                   font=("Arial", 8), fg="#8a6d00")
        self.advice_lbl.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Button(cont, text="About the evidence",
                   command=self._show_honesty).grid(row=4, column=0,
                                                    sticky="w", pady=(6, 0))
        # progress row (hidden until a generation is running)
        self.pframe = ttk.Frame(cont)
        self.pframe.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.pbar = ttk.Progressbar(self.pframe, length=430, mode="determinate")
        self.pbar.grid(row=0, column=0, padx=(0, 8))
        ttk.Button(self.pframe, text="Cancel", command=self._cancel_job).grid(row=0, column=1)
        self.pframe.grid_remove()
        if not self.audio_ok:
            self.status.set(f"Audio preview unavailable ({self.audio_err or 'no device'}) "
                            "- export still works.")
        else:
            self.status.set("Ready. Binaural -> use headphones.")
        self._update_advice()
        self._on_mode()


    def edit_bowl(self):
        """Edit the bowl as a TABLE of vibration modes, one row per mode.

        A real bowl is not a harmonic series: its modes sit at frequencies that
        are not integer multiples, each with its own decay and its own beat rate
        (the hammered shape is never perfectly circular, so every mode splits
        into a close pair). Measuring one gives the first four columns.

        The rest turn the measurement into an instrument. Every row is
        independent: one partial can beat binaurally in theta while another
        pulses isochronically and a third simply rings.
        """
        win = tk.Toplevel(self.root)
        win.title("Bowl modes")
        win.transient(self.root)
        win.grid_rowconfigure(1, weight=1)
        win.grid_columnconfigure(0, weight=1)

        tk.Label(win, justify="left", anchor="w",
                 text="One row per vibration mode. Only the frequency is "
                      "required; every other field has a sensible default.\n"
                      "band overrides the measured beat  |  duty and stereo "
                      "apply to iso only  |  beat dB sets how strongly that "
                      "mode beats."
                 ).grid(row=0, column=0, sticky="w", padx=10, pady=(8, 4))

        holder = ttk.Frame(win)
        holder.grid(row=1, column=0, padx=10, sticky="nsew")
        holder.grid_rowconfigure(0, weight=1)
        holder.grid_columnconfigure(0, weight=1)
        canvas = tk.Canvas(holder, width=980, height=280, highlightthickness=0)
        vsb = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        hsb = ttk.Scrollbar(holder, orient="horizontal", command=canvas.xview)
        grid = ttk.Frame(canvas)
        grid.bind("<Configure>",
                  lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=grid, anchor="nw")
        canvas.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")

        cols = [("freq_hz", 9), ("amp", 6), ("decay_s", 7), ("beat_hz", 7),
                ("beat_dB", 7), ("delivery", 8), ("band", 7), ("ramp_hz", 7),
                ("duty", 6), ("stereo", 6), ("rot/min", 7), ("depth", 6),
                ("strike_s", 7), ("offset_s", 7), ("note -> freq", 15)]
        for c, (name, w) in enumerate(cols):
            ttk.Label(grid, text=name, width=w,
                      font=("Arial", 8, "bold")).grid(row=0, column=c, padx=1, pady=2)

        # every named frequency the tool knows, so a mode can be set from a note
        note_vals = [""]
        for tn, tab in TUNINGS.items():
            for nm, fq in zip(CHAKRAS, tab):
                note_vals.append(f"{tn[:3]} {nm} {fq:g}")
        note_vals += [f"Sol {f:g}" for f in SOLFEGGIO_9]

        # The bowl's name travels with it: into the .bowl file, into the
        # segment, into the .seg -- so "LaSonotheque 1109" is still called that
        # a month later instead of being "6 modes 473 Hz".
        name_var = tk.StringVar(value=getattr(self, "bowl_name", "") or "")
        rows = []
        # The last complete set of modes, so the threshold can be raised and
        # lowered without losing anything.
        full_set = [list(self.bowl_modes) if self.bowl_modes else []]

        def add_row(vals=None):
            (f, a, d, b, bdb, dl, bd, rp,
             du, sp, rr, rd, ss, so) = normalise_mode(vals or (0.0,))
            r = len(rows) + 1
            ws = []
            for c, v, w in ((0, f"{f:g}" if f else "", 9), (1, f"{a:g}", 6),
                            (2, f"{d:g}", 7), (3, f"{b:g}", 7), (4, f"{bdb:g}", 7)):
                e = ttk.Entry(grid, width=w)
                e.insert(0, v)
                e.grid(row=r, column=c, padx=1, pady=1)
                ws.append(e)
            cb_d = ttk.Combobox(grid, width=7, state="readonly",
                                values=["mono", "bina", "iso"])
            cb_d.set(dl); cb_d.grid(row=r, column=5, padx=1)
            cb_b = ttk.Combobox(grid, width=6, state="readonly",
                                values=["none"] + list(BANDS))
            cb_b.set(bd); cb_b.grid(row=r, column=6, padx=1)
            ws += [cb_d, cb_b]
            for c, v, w in ((7, f"{rp:g}", 7), (8, f"{du:g}", 6), (9, f"{sp:g}", 6),
                            (10, f"{rr:g}", 7), (11, f"{rd:g}", 6),
                            (12, f"{ss:g}", 7), (13, f"{so:g}", 7)):
                e = ttk.Entry(grid, width=w)
                e.insert(0, v)
                e.grid(row=r, column=c, padx=1, pady=1)
                ws.append(e)
            cb_n = ttk.Combobox(grid, width=14, state="readonly", values=note_vals)
            cb_n.grid(row=r, column=14, padx=1)

            def _note(_e=None, _f=ws[0], _cb=cb_n):
                s = _cb.get().split()
                if s:
                    _f.delete(0, "end")
                    _f.insert(0, s[-1])
            cb_n.bind("<<ComboboxSelected>>", _note)

            def _grey(*_a, _d=cb_d, _duty=ws[8], _sph=ws[9]):
                # duty and stereo offset only exist for a gated tone; leaving
                # them live would suggest they act in mono or binaural.
                st = "normal" if _d.get() == "iso" else "disabled"
                _duty.configure(state=st)
                _sph.configure(state=st)
            cb_d.bind("<<ComboboxSelected>>", _grey)
            _grey()

            btn = ttk.Button(grid, text="X", width=3)
            btn.grid(row=r, column=15, padx=2)
            entry = {"w": ws + [cb_n], "btn": btn}

            def _del():
                for x in entry["w"]:
                    x.destroy()
                btn.destroy()
                if entry in rows:
                    rows.remove(entry)
            btn.configure(command=_del)
            rows.append(entry)

        def _fill(modes):
            for e in list(rows):
                for x in e["w"]:
                    x.destroy()
                e["btn"].destroy()
                rows.remove(e)
            for mm in modes:
                add_row(mm)

        for mm in (self.bowl_modes or []):
            add_row(mm)
        if not rows:
            add_row()

        pv = tk.StringVar(value="")
        ttk.Label(win, textvariable=pv, foreground="#555", wraplength=960,
                  justify="left").grid(row=2, column=0, sticky="w", padx=10,
                                       pady=(6, 0))

        def collect():
            got = []
            for e in rows:
                w = e["w"]

                def num(widget, default):
                    try:
                        return float(widget.get().strip().replace(",", "."))
                    except Exception:
                        return default
                f = num(w[0], 0.0)
                if f <= 0:
                    continue
                got.append((f, max(0.0, num(w[1], 1.0)), max(0.05, num(w[2], 10.0)),
                            max(0.0, num(w[3], 0.0)), min(0.0, num(w[4], 0.0)),
                            w[5].get(), w[6].get(), max(0.0, num(w[7], 0.0)),
                            min(0.9, max(0.1, num(w[8], 0.5))),
                            min(0.5, max(0.0, num(w[9], 0.0))),
                            max(0.0, num(w[10], 0.0)),
                            min(1.0, max(0.0, num(w[11], 1.0))),
                            max(0.0, num(w[12], 0.0)),
                            max(0.0, num(w[13], 0.0))))
            return got

        # ── files ────────────────────────────────────────────────────────────
        def _save():
            got = collect()
            if not got:
                pv.set("Nothing to save.")
                return
            stem = (name_var.get().strip() or "bowl").replace(" ", "_").replace("/", "-")
            path = filedialog.asksaveasfilename(
                title="Save bowl", defaultextension=".bowl",
                filetypes=[("Bowl", "*.bowl"), ("Text", "*.txt")],
                initialdir=preset_dir(BOWL_DIR),
                initialfile=f"{stem}.bowl", parent=win)
            if not path:
                return
            # Build the text BEFORE opening the file. open(path, "w") truncates
            # immediately, so a failure while formatting left a 0-byte file
            # behind -- which is exactly what happened while bowl_modes_to_text
            # still expected the old 7-field mode. Never destroy the target
            # until there is something to put in it.
            try:
                body = bowl_modes_to_text(got, name_var.get().strip()) + "\n"
            except Exception as e:
                pv.set(f"Could not format the table: {e}")
                return
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(body)
                pv.set(f"Saved {len(got)} mode(s) to {os.path.basename(path)}")
            except Exception as e:
                pv.set(f"Could not save: {e}")

        def _load():
            path = filedialog.askopenfilename(
                title="Load bowl",
                filetypes=[("Bowl", "*.bowl *.txt"), ("All files", "*.*")],
                initialdir=preset_dir(BOWL_DIR), parent=win)
            if not path:
                return
            try:
                raw_txt = open(path, encoding="utf-8").read()
                modes = parse_bowl_modes(raw_txt)
                name_var.set(bowl_name_from_text(raw_txt) or
                             os.path.splitext(os.path.basename(path))[0])
            except Exception as e:
                pv.set(f"Could not read: {e}")
                return
            if not modes:
                pv.set("No usable line in that file.")
                return
            full_set[0] = list(modes)
            _fill(modes)
            pv.set(f"{len(modes)} mode(s) loaded from {os.path.basename(path)}")

        def _from_any():
            """One button: measure whether the take rings or is held, and read
            it accordingly. The two explicit buttons stay for the cases the
            measurement gets wrong."""
            path = filedialog.askopenfilename(
                title="Recording of an instrument",
                initialdir=preset_dir(MUSIC_DIR),
                filetypes=[("Audio", "*.wav *.flac *.aiff *.aif *.ogg *.mp3"),
                           ("All files", "*.*")], parent=win)
            if not path:
                return
            pv.set("Analysing...")
            win.update_idletasks()
            try:
                modes, kind = analyse_any_wav(path)
            except Exception as e:
                pv.set(f"Could not analyse: {e}")
                return
            if not modes:
                pv.set("No clear mode found. Use one note, let it ring or hold "
                       "it, and keep the file free of other sounds.")
                return
            full_set[0] = list(modes)
            _fill(modes)
            name_var.set(os.path.splitext(os.path.basename(path))[0])
            pv.set(f"{len(modes)} mode(s) read as a {kind} sound from "
                   f"{os.path.basename(path)}. If that is wrong, use the "
                   f"struck or drone button instead.")

        def _from_drone():
            """Read a SUSTAINED sound -- didgeridoo, saxophone, tanpura, a bowl
            played with the mallet. The struck reader fits a decay slope that
            simply is not there on a held note, so it needs its own."""
            path = filedialog.askopenfilename(
                title="Recording of a sustained sound (one held note)",
                initialdir=preset_dir(MUSIC_DIR),
                filetypes=[("Audio", "*.wav *.flac *.aiff *.aif *.ogg *.mp3"),
                           ("All files", "*.*")], parent=win)
            if not path:
                return
            pv.set("Analysing the steady part...")
            win.update_idletasks()
            try:
                modes = analyse_drone_wav(path)
            except Exception as e:
                pv.set(f"Could not analyse: {e}")
                return
            if not modes:
                pv.set("No steady tone found. Use ONE held note, a few seconds "
                       "long, with nothing else playing.")
                return
            full_set[0] = list(modes)
            _fill(modes)
            name_var.set(os.path.splitext(os.path.basename(path))[0])
            pv.set(f"{len(modes)} mode(s) from the steady part of "
                   f"{os.path.basename(path)}. Decays are set long on purpose: "
                   f"a held sound has none. Check by ear.")

        def _from_wav():
            path = filedialog.askopenfilename(
                title="Recording of a struck bowl",
                initialdir=preset_dir(MUSIC_DIR),
                filetypes=[("Audio", "*.wav *.flac *.aiff *.aif *.ogg *.mp3"),
                           ("All files", "*.*")], parent=win)
            if not path:
                return
            pv.set("Analysing...")
            win.update_idletasks()
            try:
                modes = analyse_bowl_wav(path, min_amp=0.0)
            except Exception as e:
                pv.set(f"Could not analyse: {e}")
                return
            if not modes:
                pv.set("No clear mode found. Record a single strike, let it ring, "
                       "and keep the file free of other sounds.")
                return
            full_set[0] = list(modes)
            _fill(modes)
            name_var.set(os.path.splitext(os.path.basename(path))[0])
            pv.set(f"{len(modes)} mode(s) measured from {os.path.basename(path)}. "
                   f"Set a threshold above and press Apply to drop the faint "
                   f"ones, then check by ear.")

        # Threshold applied to whatever is in the table, not only to a fresh
        # analysis: a measured bowl often shows a dozen faint peaks that are
        # measurement noise rather than the instrument, and the useful cut
        # depends on the recording. Editable, so it can be judged by ear.
        tf = ttk.Frame(win)
        tf.grid(row=3, column=0, sticky="w", padx=10, pady=(6, 0))
        ttk.Label(tf, text="Keep modes >=").pack(side="left")
        v_minamp = tk.StringVar(value="2")
        ttk.Entry(tf, textvariable=v_minamp, width=5).pack(side="left", padx=2)
        ttk.Label(tf, text="% of the strongest").pack(side="left")

        def _apply_threshold():
            # Filter from the FULL set kept aside, never from what is currently
            # displayed: otherwise raising the threshold then lowering it again
            # could not bring the modes back -- they had already been deleted.
            got = full_set[0] or collect()
            if not got:
                pv.set("Nothing to filter.")
                return
            full_set[0] = got
            try:
                thr = float(v_minamp.get().strip().replace(",", ".")) / 100.0
            except ValueError:
                pv.set("Threshold must be a number.")
                return
            amax = max(mm[1] for mm in got) or 1.0
            kept = [mm for mm in got if mm[1] / amax >= thr]
            if not kept:
                pv.set("That threshold removes every mode -- lower it.")
                return
            dropped = len(got) - len(kept)
            _fill(kept)
            pv.set(f"{len(kept)} of {len(got)} kept ({dropped} below "
                   f"{thr * 100:g}%). Lower the threshold and Apply again to "
                   f"bring them back.")

        ttk.Button(tf, text="Apply", width=7,
                   command=_apply_threshold).pack(side="left", padx=(8, 2))

        pf = ttk.Frame(win)
        pf.grid(row=4, column=0, sticky="w", padx=10, pady=(6, 0))
        ttk.Label(pf, text="Start from:").pack(side="left")
        for nm in BOWL_PRESETS:
            ttk.Button(pf, text=nm.replace("Generic ", ""), width=8,
                       command=lambda n=nm: (_fill(BOWL_PRESETS[n]),
                                             name_var.set(n))).pack(side="left", padx=2)
        ttk.Button(pf, text="+ row", width=7,
                   command=lambda: (add_row(),
                                    full_set.__setitem__(0, []))).pack(side="left",
                                                                      padx=(10, 2))
        ttk.Button(pf, text="Save...", width=8,
                   command=_save).pack(side="left", padx=(14, 2))
        ttk.Button(pf, text="Load...", width=8,
                   command=_load).pack(side="left", padx=2)
        ttk.Label(pf, text="Name").pack(side="left", padx=(14, 2))
        ttk.Entry(pf, textvariable=name_var, width=24).pack(side="left")

        def _apply(close=True):
            got = collect()
            if not got:
                pv.set("No usable row -- the ratio-based bowl will be used.")
                self.bowl_modes = []
                self.bowl_name = ""
            else:
                self.bowl_modes = got
                self.bowl_name = name_var.get().strip()
                forced = [f"{m[0]:g}Hz={m[6]}" for m in got if m[6] in BANDS]
                pv.set(f"{len(got)} mode(s)"
                       + (f"; forced: {', '.join(forced)}" if forced else ""))
            self._refresh_bowl_label()
            if close:
                win.destroy()

        bf = ttk.Frame(win)
        bf.grid(row=5, column=0, pady=(8, 10))
        ttk.Button(bf, text="Analyse a WAV...",
                   command=_from_any).pack(side="left", padx=4)
        ttk.Button(bf, text="struck", width=7,
                   command=_from_wav).pack(side="left", padx=1)
        ttk.Button(bf, text="drone", width=7,
                   command=_from_drone).pack(side="left", padx=1)
        ttk.Button(bf, text="Check", command=lambda: _apply(False)).pack(side="left", padx=4)
        ttk.Button(bf, text="Use these modes", command=_apply).pack(side="left", padx=4)
        ttk.Button(bf, text="Clear (use ratios)",
                   command=lambda: (_fill([]), _apply())).pack(side="left", padx=4)

    def _refresh_bowl_label(self):
        # Fundamental/Warble availability depends on whether modes are loaded,
        # so the mode handler has to run again whenever that changes.
        try:
            self._on_mode()
        except Exception:
            pass
        if self.bowl_modes:
            nm_ = getattr(self, "bowl_name", "")
            self.bowl_lbl.config(text=(f"{nm_} - " if nm_ else "")
                                 + f"{len(self.bowl_modes)} modes "
                                   f"({self.bowl_modes[0][0]:g} Hz...)")
        else:
            self.bowl_lbl.config(text="ratios")

    def _show_solfeggio_note(self):
        """What these frequencies are, and what they are not."""
        win = tk.Toplevel(self.root)
        win.title("Solfeggio frequencies")
        win.transient(self.root)
        # Let the text follow the window when it is resized.
        win.grid_rowconfigure(0, weight=1)
        win.grid_columnconfigure(0, weight=1)
        txt = scrolledtext.ScrolledText(win, wrap="word", width=78, height=28,
                                        padx=12, pady=12)
        txt.grid(row=0, column=0, sticky="nsew")
        txt.insert("1.0", SOLFEGGIO_NOTE)
        txt.config(state="disabled")
        ttk.Button(win, text="Close", command=win.destroy).grid(row=1, column=0,
                                                                pady=(0, 10))

    def _show_honesty(self):
        """What this tool can and cannot claim. Same spirit as the TB-303 note:
        say what it is before saying what it does."""
        win = tk.Toplevel(self.root)
        win.title("Brainwave Studio -- what the evidence supports")
        win.transient(self.root)
        # Let the text follow the window when it is resized.
        win.grid_rowconfigure(0, weight=1)
        win.grid_columnconfigure(0, weight=1)
        txt = tk.Text(win, wrap="word", width=84, height=26, padx=12, pady=12)
        txt.grid(row=0, column=0, sticky="nsew")
        txt.insert("1.0", HONESTY_NOTE)
        txt.config(state="disabled")
        ttk.Button(win, text="Close", command=win.destroy).grid(row=1, column=0,
                                                                pady=(0, 10))

    def _update_advice(self, *_):
        """Re-check the current settings and show anything that would stop the
        beat from existing at all."""
        try:
            mode = self.mode.get()
            carrier = float(self.carrier.get())
            beat = float(self.beat.get())
            try:
                dur = float(self.duration.get())
            except Exception:
                dur = None
            msgs = check_parameters(mode, carrier, beat, dur)
        except Exception:
            self.advice.set("")
            return
        errs = [m for l, m in msgs if l == 'error']
        warns = [m for l, m in msgs if l == 'warn']
        infos = [m for l, m in msgs if l == 'info']
        if errs:
            self.advice_lbl.config(fg="#a00")
            self.advice.set("[!] " + "\n[!] ".join(errs))
        elif warns:
            self.advice_lbl.config(fg="#8a6d00")
            self.advice.set("[~] " + "\n[~] ".join(warns))
        elif infos:
            self.advice_lbl.config(fg="#555")
            self.advice.set(infos[0])
        else:
            self.advice.set("")

    def _build_controls(self, frm):
        pad = dict(padx=6, pady=3)
        r = 0
        # Second value and shape of Beat level and Music level (3.11.2)
        self.lvl_env, self.lvl_db2, self.lvl_shape, self.lvl_timing = {}, {}, {}, {}
        self.lvl_preview = {}
        ttk.Label(frm, text="Mode").grid(row=r, column=0, sticky="w", **pad)
        self.mode = tk.StringVar(value="binaural")
        mf = ttk.Frame(frm)
        mf.grid(row=r, column=1, columnspan=3, sticky="w", **pad)
        for i, (lbl, val) in enumerate([("Binaural", "binaural"),
                                        ("Isochronic", "isochronic"),
                                        ("Monaural", "monaural"), ("Bowl", "bowl")]):
            ttk.Radiobutton(mf, text=lbl, value=val, variable=self.mode,
                            command=self._on_mode).grid(row=0, column=i, padx=2)
        self.bowl_btn = ttk.Button(mf, text="Edit bowl...", width=11,
                                   command=self.edit_bowl)
        self.bowl_btn.grid(row=0, column=4, padx=(10, 2))
        self.bowl_lbl = ttk.Label(mf, text="", foreground="#555")
        self.bowl_lbl.grid(row=0, column=5, padx=(4, 0), sticky="w")
        r += 1

        self.carrier_lbl = ttk.Label(frm, text="Carrier (Hz)")
        self.carrier_lbl.grid(row=r, column=0, sticky="w", **pad)
        self.carrier = tk.DoubleVar(value=200.0)
        self.carrier_spin = ttk.Spinbox(frm, from_=50, to=1100, increment=10, width=8,
                                        textvariable=self.carrier)
        self.carrier_spin.grid(row=r, column=1, sticky="w", **pad)
        r += 1

        self.beat_lbl = ttk.Label(frm, text="Beat (Hz)")
        self.beat_lbl.grid(row=r, column=0, sticky="w", **pad)
        self.beat = tk.DoubleVar(value=6.0)
        self.beat_spin = ttk.Spinbox(frm, from_=0.5, to=40, increment=0.5, width=8,
                                     textvariable=self.beat)
        self.beat_spin.grid(row=r, column=1, sticky="w", **pad)
        self.use_ramp = tk.BooleanVar(value=False)
        self.ramp_chk = ttk.Checkbutton(frm, text="Ramp to", variable=self.use_ramp,
                                        command=self._on_ramp)
        self.ramp_chk.grid(row=r, column=2, sticky="e", **pad)
        self.beat_end = tk.DoubleVar(value=10.0)
        self.ramp_spin = ttk.Spinbox(frm, from_=0.5, to=40, increment=0.5, width=8,
                                     textvariable=self.beat_end, state="disabled")
        self.ramp_spin.grid(row=r, column=3, sticky="w", **pad)
        r += 1

        ttk.Label(frm, text="Bands (beat)").grid(row=r, column=0, sticky="w", **pad)
        bf = ttk.Frame(frm)
        bf.grid(row=r, column=1, columnspan=3, sticky="w", **pad)
        for i, (lbl, val) in enumerate(BANDS.items()):
            ttk.Button(bf, text=lbl, width=6,
                       command=lambda v=val: self.beat.set(v)).grid(row=0, column=i, padx=1)
        r += 1

        ttk.Label(frm, text="Tuning").grid(row=r, column=0, sticky="w", **pad)
        self.tuning = tk.StringVar(value="A=440 (notes)")
        ttk.Combobox(frm, textvariable=self.tuning, values=list(TUNINGS),
                     state="readonly", width=15).grid(row=r, column=1, columnspan=2,
                                                       sticky="w", **pad)
        r += 1

        ttk.Label(frm, text="Chakra (carrier)").grid(row=r, column=0, sticky="w", **pad)
        cf = ttk.Frame(frm)
        cf.grid(row=r, column=1, columnspan=3, sticky="w", **pad)
        for i, name in enumerate(CHAKRAS):
            ttk.Button(cf, text=name, width=7,
                       command=lambda idx=i: self._set_chakra(idx)).grid(row=0, column=i, padx=1)
        ttk.Button(cf, text="Add all 7", width=9,
                   command=self.add_chakra_sequence).grid(row=0, column=len(CHAKRAS),
                                                          padx=(8, 1))
        ttk.Button(cf, text="Add all 9", width=9,
                   command=self.add_solfeggio_sequence).grid(
                       row=0, column=len(CHAKRAS) + 1, padx=1)
        r += 1

        # Pick ONE Solfeggio frequency by intent. The chakra buttons only cover
        # the seven of the selected tuning, so 174 and 285 -- which match no
        # chakra in any convention -- were otherwise reachable only by typing
        # the number, which means knowing it by heart.
        ttk.Label(frm, text="Solfeggio (single)").grid(row=r, column=0,
                                                       sticky="w", **pad)
        frm_sol = ttk.Frame(frm)
        frm_sol.grid(row=r, column=1, columnspan=3, sticky="w", **pad)
        self.solfeggio_pick = tk.StringVar(value="")
        _vals = [f"{f:g} Hz  -  {SOLFEGGIO_CLAIMS[f]}" for f in SOLFEGGIO_9]
        _cb = ttk.Combobox(frm_sol, textvariable=self.solfeggio_pick, width=44,
                           state="readonly", values=_vals)
        _cb.pack(side="left")

        def _pick_solfeggio(*_):
            s = self.solfeggio_pick.get()
            if not s:
                return
            try:
                self.carrier.set(float(s.split("Hz")[0].strip()))
                self.status.set(f"Carrier set to {s}. Claimed effect only -- "
                                f"see the note.")
            except Exception:
                pass
        self.solfeggio_pick.trace_add("write", _pick_solfeggio)
        ttk.Button(frm_sol, text="?", width=3,
                   command=self._show_solfeggio_note).pack(side="left", padx=(6, 0))
        ttk.Label(frm_sol, text="no medical basis - see ?",
                  foreground="#8a6d00", font=("Arial", 8)).pack(side="left",
                                                               padx=(6, 0))
        r += 1

        ttk.Label(frm, text="Duration (s)").grid(row=r, column=0, sticky="w", **pad)
        self.duration = tk.DoubleVar(value=300.0)
        ttk.Spinbox(frm, from_=1, to=7200, increment=30, width=8,
                    textvariable=self.duration).grid(row=r, column=1, sticky="w", **pad)
        r += 1

        self.duty_lbl = ttk.Label(frm, text="Isochronic duty")
        self.duty_lbl.grid(row=r, column=0, sticky="w", **pad)
        self.duty = tk.DoubleVar(value=0.5)
        # Stereo offset of the isochronic pulses, as a fraction of one beat
        # period. Purely spatial: the pulses alternate between the ears and the
        # sound seems to move. It does NOT focus anything inside the head.
        self.stereo_phase = tk.DoubleVar(value=0.0)
        # Measured-bowl model: a table of independent vibration modes. Empty
        # means the historic ratio-based bowl.
        self.bowl_modes = []
        self.bowl_name = ""
        self.duty_scale = ttk.Scale(frm, from_=0.1, to=0.9, variable=self.duty, length=150)
        self.duty_scale.grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        r += 1

        # Stereo offset of the pulses (isochronic only)
        self.sph_lbl = ttk.Label(frm, text="Stereo offset")
        self.sph_lbl.grid(row=r, column=0, sticky="w", **pad)
        self.sph_scale = ttk.Scale(frm, from_=0.0, to=0.5,
                                   variable=self.stereo_phase, length=150)
        self.sph_scale.grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        self.sph_val = ttk.Label(frm, text="", width=26)
        self.sph_val.grid(row=r, column=3, sticky="w", **pad)

        def _show_sph(*_):
            try:
                v = float(self.stereo_phase.get())
            except Exception:
                return
            deg = v * 360.0
            if v < 0.01:
                self.sph_val.config(text="0 deg (both ears together)")
            else:
                self.sph_val.config(
                    text=f"{deg:.0f} deg -- headphones only"
                         + ("; cancels on speakers" if v > 0.4 else ""))
        self.stereo_phase.trace_add("write", _show_sph)
        _show_sph()
        r += 1

        # Drone
        ttk.Label(frm, text="Drone (masking)").grid(row=r, column=0, sticky="w", **pad)
        self.drone_level = tk.DoubleVar(value=0.0)
        ttk.Scale(frm, from_=0.0, to=0.5, variable=self.drone_level, length=150).grid(
            row=r, column=1, columnspan=2, sticky="w", **pad)
        self.loop = tk.BooleanVar(value=True)
        ttk.Checkbutton(frm, text="Loop (preview)", variable=self.loop).grid(
            row=r, column=3, sticky="w", **pad)
        r += 1

        # Noise + color
        ttk.Label(frm, text="Noise").grid(row=r, column=0, sticky="w", **pad)
        # Beat level relative to the music, in dB. 0 = beat in front (a test
        # tone); -20 = the commercial "meditation music" balance, where the beat
        # is present but never heard as such.
        self.tone_db = tk.DoubleVar(value=0.0)
        self.noise = tk.DoubleVar(value=0.0)
        ttk.Scale(frm, from_=0.0, to=0.4, variable=self.noise, length=150).grid(
            row=r, column=1, columnspan=2, sticky="w", **pad)
        self.noise_color = tk.StringVar(value="pink")
        ttk.Combobox(frm, textvariable=self.noise_color, values=NOISE_COLORS,
                     state="readonly", width=7).grid(row=r, column=3, sticky="w", **pad)
        r += 1

        # Rotation: a slow constant-power pan of the whole mix. Global, like
        # drone and noise, so the image keeps turning across segment joins.
        ttk.Label(frm, text="Rotation (turns/min)").grid(row=r, column=0, sticky="w", **pad)
        self.rot_rpm = tk.DoubleVar(value=0.0)
        self.rot_depth = tk.DoubleVar(value=1.0)
        frm_rot = ttk.Frame(frm)
        frm_rot.grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        ttk.Scale(frm_rot, from_=0.0, to=6.0, variable=self.rot_rpm,
                  length=110).pack(side="left")
        ttk.Label(frm_rot, text="depth").pack(side="left", padx=(8, 2))
        ttk.Scale(frm_rot, from_=0.0, to=1.0, variable=self.rot_depth,
                  length=70).pack(side="left")
        self.lbl_rot = ttk.Label(frm, text="", width=30)
        self.lbl_rot.grid(row=r, column=3, sticky="w", **pad)

        def _show_rot(*_):
            try:
                v, d = float(self.rot_rpm.get()), float(self.rot_depth.get())
            except Exception:
                return
            if v < 0.05 or d < 0.02:
                self.lbl_rot.config(text="off (centred)")
            else:
                self.lbl_rot.config(
                    text=f"{v:.1f}/min = 1 turn / {60.0 / v:.0f}s, depth {d:.2f}")
        self.rot_rpm.trace_add("write", _show_rot)
        self.rot_depth.trace_add("write", _show_rot)
        _show_rot()
        r += 1

        # Beat level relative to the music. This is the control that separates a
        # test tone from a listenable track: commercial meditation audio sits the
        # beat 18-25 dB under the music.
        # Range goes to -80 dB. A 16-bit WAV has its noise floor at -96 dBFS, so
        # anything below about -90 no longer exists in the file at all -- -80 is
        # already inaudible while remaining representable. The slider alone
        # cannot resolve that span (the useful -30..0 would sit in the top
        # third), hence the entry box beside it for exact values.
        ttk.Label(frm, text="Beat level (dB)").grid(row=r, column=0, sticky="w", **pad)
        frm_tone = ttk.Frame(frm)
        frm_tone.grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        ttk.Scale(frm_tone, from_=-80.0, to=0.0, variable=self.tone_db,
                  length=150).pack(side="left")
        self.ent_tone_db = ttk.Entry(frm_tone, width=6)
        self.ent_tone_db.pack(side="left", padx=(6, 0))
        self.lbl_tone_db = ttk.Label(frm, text="0 dB", width=30)
        self.lbl_tone_db.grid(row=r, column=3, sticky="w", **pad)

        def _show_tone_db(*_):
            try:
                v = float(self.tone_db.get())
            except Exception:
                return
            hint = ("beat in front" if v > -6 else
                    "blended" if v > -14 else
                    "under the music" if v > -40 else
                    "inaudible in practice" if v > -75 else
                    "effectively silent")
            self.lbl_tone_db.config(text=f"{v:.1f} dB  {hint}")
            if str(self.ent_tone_db.tk.call("focus")) != str(self.ent_tone_db):
                self.ent_tone_db.delete(0, "end")
                self.ent_tone_db.insert(0, f"{v:.1f}")

        def _tone_db_typed(_e=None):
            try:
                v = float(self.ent_tone_db.get().strip().replace(",", "."))
            except ValueError:
                _show_tone_db(); return
            self.tone_db.set(max(-80.0, min(0.0, v)))
        self.ent_tone_db.bind("<Return>", _tone_db_typed)
        self.ent_tone_db.bind("<FocusOut>", _tone_db_typed)
        self.tone_db.trace_add("write", _show_tone_db)
        _show_tone_db()
        # Two separate followers: the drone is tuned to the carrier and masks
        # the beat directly, the noise is broadband. Wanting one to follow Beat
        # level and not the other is a real case, so they get a box each.
        self.level_drone = tk.BooleanVar(value=False)
        self.level_noise = tk.BooleanVar(value=False)
        ttk.Label(frm_tone, text="also:").pack(side="left", padx=(8, 2))
        ttk.Checkbutton(frm_tone, text="drone",
                        variable=self.level_drone).pack(side="left")
        ttk.Checkbutton(frm_tone, text="noise",
                        variable=self.level_noise).pack(side="left", padx=(4, 0))
        r += 1
        r = self._level_shape_row(frm, r, pad, "tone", self.tone_db)

        # Background music (loaded file, mixed under the tones, looped)
        ttk.Button(frm, text="Load music...", command=self.load_music_file).grid(
            row=r, column=0, sticky="w", **pad)
        self.music = None
        self.music_path = None
        # Global bed: its own layer, mixed on top of the assembled session and
        # of whatever music the individual segments carry.
        self.global_music = None
        self.global_music_path = None
        self.global_music_level = 0.25
        self.session_envelope = None
        self.session_scope = False
        self.music_name = tk.StringVar(value="(none)")
        ttk.Label(frm, textvariable=self.music_name, foreground="#666",
                  width=22).grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        frm_x = ttk.Frame(frm)
        frm_x.grid(row=r, column=3, sticky="w", **pad)
        ttk.Button(frm_x, text="X", width=2, command=self.clear_music).pack(side="left")
        # Off: the file plays once, then silence (a spoken phrase must not start
        # again before the segment ends). On: looped, as before.
        self.music_loop_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(frm_x, text="Loop", variable=self.music_loop_var).pack(side="left", padx=(6, 0))
        r += 1
        # Music level in dB, to be comparable with Beat level: a mix is judged by
        # the DIFFERENCE between the two, and that difference is only readable
        # when both are on the same scale. music_level stays linear internally
        # because that is what the renderer multiplies by.
        ttk.Label(frm, text="Music level (dB)").grid(row=r, column=0, sticky="w", **pad)
        self.music_level = tk.DoubleVar(value=0.25)
        self.music_db = tk.DoubleVar(value=round(20.0 * math.log10(0.25), 1))
        frm_mus = ttk.Frame(frm)
        frm_mus.grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        ttk.Scale(frm_mus, from_=-80.0, to=0.0, variable=self.music_db,
                  length=150).pack(side="left")
        self.ent_music_db = ttk.Entry(frm_mus, width=6)
        self.ent_music_db.pack(side="left", padx=(6, 0))
        self.lbl_music_db = ttk.Label(frm, text="", width=30)
        self.lbl_music_db.grid(row=r, column=3, sticky="w", **pad)

        def _sync_music_db(*_):
            try:
                db = float(self.music_db.get())
            except Exception:
                return
            self.music_level.set(10.0 ** (db / 20.0))
            try:
                gap = db - float(self.tone_db.get())
            except Exception:
                gap = 0.0
            self.lbl_music_db.config(text=f"{db:.1f} dB   ({gap:+.0f} dB vs beat)")
            if str(self.ent_music_db.tk.call("focus")) != str(self.ent_music_db):
                self.ent_music_db.delete(0, "end")
                self.ent_music_db.insert(0, f"{db:.1f}")

        def _music_db_typed(_e=None):
            try:
                v = float(self.ent_music_db.get().strip().replace(",", "."))
            except ValueError:
                _sync_music_db(); return
            self.music_db.set(max(-80.0, min(0.0, v)))
        self.ent_music_db.bind("<Return>", _music_db_typed)
        self.ent_music_db.bind("<FocusOut>", _music_db_typed)
        self.music_db.trace_add("write", _sync_music_db)
        self.tone_db.trace_add("write", _sync_music_db)
        _sync_music_db()
        r += 1
        r = self._level_shape_row(frm, r, pad, "music", self.music_db)
        # Ducking: music dips when the tones are loud (0 = off)
        ttk.Label(frm, text="Ducking").grid(row=r, column=0, sticky="w", **pad)
        self.duck = tk.DoubleVar(value=0.0)
        ttk.Scale(frm, from_=0.0, to=0.9, variable=self.duck, length=150).grid(
            row=r, column=1, columnspan=2, sticky="w", **pad)
        r += 1

        btns = ttk.Frame(frm)
        btns.grid(row=r, column=0, columnspan=4, pady=(10, 2))
        self.play_btn = ttk.Button(btns, text="Play", command=self.play)
        self.play_btn.grid(row=0, column=0, padx=4)
        ttk.Button(btns, text="Stop", command=self.stop).grid(row=0, column=1, padx=4)
        self.save_btn = ttk.Button(btns, text="Export", command=self.save)
        self.save_btn.grid(row=0, column=2, padx=4)
        # Listening aid only: Play and Play session can leave the global music
        # out. Generate audio always includes it -- it is part of the session.
        self.hear_global = tk.BooleanVar(value=True)
        ttk.Checkbutton(btns, text="Hear global music",
                        variable=self.hear_global).grid(row=0, column=3, padx=(10, 0))

    @staticmethod
    def _shape_picker(parent, enabled, shape, timing, use_ratio=None):
        """Only trapezoids need a timing choice; keep it under the shape."""
        stack = ttk.Frame(parent)
        combo = ttk.Combobox(stack, textvariable=shape, values=LEVEL_SHAPES,
                             state="readonly", width=max(map(len, LEVEL_SHAPES)))
        combo.pack(anchor="w")
        row = ttk.Frame(stack)
        ttk.Label(row, text="Timing %").pack(side="left")
        ratios = ttk.Combobox(row, textvariable=timing, values=tuple(TRAPEZOID_TIMINGS),
                              state="readonly", width=9)
        ratios.pack(side="left", padx=(3, 0))

        def custom():
            value = simpledialog.askstring("Custom trapezoid timing",
                "Attack / hold / release (%)\nFor example: 7/78/15. The total must be 100.",
                initialvalue=timing.get(), parent=stack.winfo_toplevel())
            if value is not None:
                try:
                    timing.set("/".join(map(str, _trapezoid_phases(value))))
                except ValueError as exc:
                    messagebox.showerror("Invalid timing", str(exc), parent=stack.winfo_toplevel())
        ttk.Button(row, text="Custom...", command=custom).pack(side="left", padx=(3, 0))

        # A native combobox can own the focus in a Tcl-only popdown while
        # writing its variable. Refresh once more after Tk commits the choice.
        def selected(_):
            stack.after_idle(lambda: stack.event_generate("<<LevelProfileSelected>>"))
        for control in (combo, ratios):
            control.bind("<<ComboboxSelected>>", selected, add="+")

        def update(*_):
            on = bool(enabled.get())
            combo.configure(state="readonly" if on else "disabled")
            if on and shape.get() in TRAPEZOIDS and (use_ratio is None or use_ratio.get()):
                row.pack(anchor="w", pady=(2, 0))
            else:
                row.pack_forget()
        for var in (enabled, shape):
            var.trace_add("write", update)
        if use_ratio is not None:
            use_ratio.trace_add("write", update)
        update()
        return stack, combo

    def _level_shape_row(self, frm, r, pad, which, first_db):
        """Second level and shape of the beat or segment music."""
        on = tk.BooleanVar(value=False)
        db2 = tk.DoubleVar(value=-20.0)
        shape = tk.StringVar(value="ramp")
        timing = self.lvl_timing[which] = tk.StringVar(value=DEFAULT_TIMING)
        self.lvl_env[which], self.lvl_db2[which], self.lvl_shape[which] = on, db2, shape
        ttk.Checkbutton(frm, text="  Second level", variable=on).grid(
            row=r, column=0, sticky="w", **pad)
        box = ttk.Frame(frm)
        box.grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        scale = ttk.Scale(box, from_=-80.0, to=0.0, variable=db2, length=150)
        scale.pack(side="left")
        ent = ttk.Entry(box, width=6)
        ent.pack(side="left", padx=(6, 0))
        picker, _ = self._shape_picker(box, on, shape, timing)
        picker.pack(side="left", padx=(8, 0))
        label = self.lvl_preview[which] = tk.StringVar(value="")
        # Negative width = at least 34 characters: a positive width is fixed
        # and cut the end of a named profile ("trapezoid smooth: ... -36 d").
        lbl = ttk.Label(frm, textvariable=label, width=-34, wraplength=250, justify="left")
        lbl.grid(row=r, column=3, sticky="w", **pad)

        def show(*_):
            try:
                v1, v2 = float(first_db.get()), float(db2.get())
            except Exception:
                return
            enabled = bool(on.get())
            sh = shape.get() if shape.get() in LEVEL_SHAPES else "ramp"
            try:
                duration = float(self.duration.get())
            except (ValueError, tk.TclError):
                duration = None
            label.set(profile_caption(enabled, sh, v1, v2, timing.get(), duration))
            # focus_get() resolves Tk's private combobox popdown as a Python
            # widget and can raise KeyError during a selection.
            if str(ent.tk.call("focus")) != str(ent):
                ent.configure(state="normal")        # a disabled entry ignores edits
                ent.delete(0, "end")
                ent.insert(0, f"{v2:.1f}")
            ent.configure(state="normal" if enabled else "disabled")
            scale.state(["!disabled"] if enabled else ["disabled"])

        def typed(_e=None):
            try:
                v = float(ent.get().strip().replace(",", "."))
            except ValueError:
                show()
                return
            db2.set(max(-80.0, min(0.0, v)))
        ent.bind("<Return>", typed)
        ent.bind("<FocusOut>", typed)
        watch_profile(picker, (on, db2, shape, timing, first_db, self.duration), show)
        return r + 1

    def _panel_level_pair(self, which):
        """{second key: linear value, shape key: shape} from the panel, or {}."""
        if not self.lvl_env[which].get():
            return {}
        return self._level_pair(which, self._dget(self.lvl_db2[which], -20.0),
                                self.lvl_shape[which].get(), self.lvl_timing[which].get())

    @staticmethod
    def _level_pair(which, second_db, shape, timing):
        _, k2, ks = LEVEL_KEYS[which]
        pair = {k2: 10.0 ** (second_db / 20.0), ks: shape if shape in LEVEL_SHAPES else "ramp"}
        if shape in TRAPEZOIDS and timing != DEFAULT_TIMING:
            pair[which + "_timing"] = "/".join(map(str, _trapezoid_phases(timing)))
        return pair

    def _load_level_pair(self, which, seg):
        """Put a segment's second level and shape back on the panel."""
        _, k2, ks = LEVEL_KEYS[which]
        self.lvl_timing[which].set(seg.get(which + "_timing", DEFAULT_TIMING))
        if seg.get(k2) is None:
            self.lvl_env[which].set(False)
            return
        self.lvl_db2[which].set(round(20.0 * math.log10(max(float(seg[k2]), 1e-6)), 1))
        self.lvl_shape[which].set(seg.get(ks) or "ramp")
        self.lvl_env[which].set(True)

    def _build_session(self, frm):
        # 32 chars truncated the label: with beat and music levels a line runs
        # to ~50 characters, so the dB values were computed but never seen.
        # exportselection=False: by default Tk drops a listbox selection as soon
        # as text is selected in ANY other field -- clicking a dB box then left
        # no segment selected, and the value typed there went nowhere.
        self.seg_list = tk.Listbox(frm, width=52, height=12, activestyle="none",
                                   exportselection=False)
        self.seg_list.grid(row=0, column=0, columnspan=3, sticky="nsew")
        sb = ttk.Scrollbar(frm, orient="vertical", command=self.seg_list.yview)
        sb.grid(row=0, column=3, sticky="ns")
        # Horizontal scrollbar: a line carrying mode, carrier, beat, duration,
        # beat level, music name and music level is longer than any sensible
        # fixed width, and silently truncating it hides the very values the
        # user added it for.
        hsb = ttk.Scrollbar(frm, orient="horizontal", command=self.seg_list.xview)
        hsb.grid(row=1, column=0, columnspan=3, sticky="ew")
        self.seg_list.config(yscrollcommand=sb.set, xscrollcommand=hsb.set)
        # Single click loads it: a double-click nobody discovers is why the
        # panel seemed to forget a segment's settings.
        self.seg_list.bind("<<ListboxSelect>>", self._load_segment)
        self.seg_list.bind("<Double-Button-1>", self._load_segment)

        self.total_lbl = tk.StringVar(value="Total: 0:00")
        frm_tot = ttk.Frame(frm)
        frm_tot.grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Label(frm_tot, textvariable=self.total_lbl).pack(side="left")
        # Crossfade between segments and fade at both ends, in seconds. Both
        # were fixed (2 s and 3 s); 0 s joins the segments end to end. Saved in
        # the .seg as 'session = {...}' when they differ from the defaults.
        self.xfade_var = tk.StringVar(value=f"{SESSION_DEFAULTS['crossfade']:g}")
        self.fade_var = tk.StringVar(value=f"{SESSION_DEFAULTS['fade']:g}")
        ttk.Label(frm_tot, text="   Crossfade (s)").pack(side="left")
        ttk.Entry(frm_tot, textvariable=self.xfade_var, width=4).pack(side="left", padx=(2, 0))
        ttk.Label(frm_tot, text="  Fade (s)").pack(side="left")
        ttk.Entry(frm_tot, textvariable=self.fade_var, width=4).pack(side="left", padx=(2, 0))
        self.xfade_var.trace_add("write", lambda *_: self._update_total())

        b = ttk.Frame(frm)
        b.grid(row=3, column=0, columnspan=4, pady=6)
        ttk.Button(b, text="+ Add", width=6, command=self.add_segment).grid(row=0, column=0, padx=1)
        ttk.Button(b, text="Update", width=7, command=self.update_segment).grid(row=0, column=1, padx=1)
        ttk.Button(b, text="Del", width=6, command=self.remove_segment).grid(row=0, column=2, padx=1)
        ttk.Button(b, text="Up", width=5,
                   command=lambda: self.move_segment(-1)).grid(row=0, column=3, padx=1)
        ttk.Button(b, text="Down", width=5,
                   command=lambda: self.move_segment(1)).grid(row=0, column=4, padx=1)
        ttk.Button(b, text="Clear", width=6, command=self.clear_segments).grid(row=0, column=5, padx=1)

        bm = ttk.Frame(frm)
        bm.grid(row=4, column=0, columnspan=4, pady=(2, 0))
        ttk.Button(bm, text="Set GLOBAL music", command=self.set_global_music).grid(
            row=0, column=0, padx=2)
        ttk.Button(bm, text="Remove global", command=self.clear_global_music).grid(
            row=0, column=1, padx=2)
        # Session level: used by segments that have none of their own (older
        # sessions) and as the starting value. "Apply to all" copies it into
        # every segment. The global level can be changed at any time: it used to be asked
        # once, when the file was chosen, and the only way to change it was to
        # choose the file again.
        self.global_db = tk.DoubleVar(value=-6.0)
        # ONE box for the global level, committed with Apply (or Enter). With a
        # segment selected it sets the level under THAT segment only; with none
        # selected, the session level (used by every segment that has no level
        # of its own). Typing or the arrows only change the box: nothing is
        # written until Apply, and clicking another segment simply reloads the
        # box with that segment's value.
        gsp = ttk.Spinbox(bm, from_=-60.0, to=0.0, increment=1.0, width=5,
                          textvariable=self.global_db)
        gsp.grid(row=0, column=2, padx=(8, 0))
        gsp.bind("<Return>", lambda e: self.apply_global_level())
        self._gl_target = None
        ttk.Label(bm, text="dB").grid(row=0, column=3, padx=(2, 0))
        self.global_target = tk.StringVar(value="(default)")
        ttk.Label(bm, textvariable=self.global_target, foreground="#555").grid(
            row=0, column=4, padx=(4, 0))
        ttk.Button(bm, text="Apply", width=6, command=self.apply_global_level).grid(
            row=0, column=5, padx=(8, 0))
        # Back to one level everywhere: the box's value on every segment and as
        # the session level.
        ttk.Button(bm, text="Apply to all", command=self.apply_global_to_all).grid(
            row=0, column=6, padx=(4, 0))
        self.global_lbl = tk.StringVar(value="(none)")
        ttk.Label(bm, textvariable=self.global_lbl, foreground="#555").grid(
            row=1, column=0, columnspan=7, padx=(8, 0), sticky="w")
        # Second level of the global music under a segment, and its shape
        # (3.11.2). Written by Apply (the selected segment) and Apply to all,
        # like the level itself; the session level stays one constant value.
        self.global_env = tk.BooleanVar(value=False)
        self.global_db2 = tk.DoubleVar(value=-20.0)
        self.global_shape = tk.StringVar(value="ramp")
        self.global_timing = tk.StringVar(value=DEFAULT_TIMING)
        gen = ttk.Frame(bm)
        gen.grid(row=2, column=0, columnspan=7, padx=(8, 0), sticky="w")
        ttk.Checkbutton(gen, text="Second level", variable=self.global_env).pack(side="left")
        self.gsp2 = ttk.Spinbox(gen, from_=-60.0, to=0.0, increment=1.0, width=5,
                                textvariable=self.global_db2)
        self.gsp2.pack(side="left", padx=(6, 0))
        self.gsp2.bind("<Return>", lambda e: self.apply_global_level())
        ttk.Label(gen, text="dB").pack(side="left", padx=(2, 0))
        picker, self.gshape_cb = self._shape_picker(
            gen, self.global_env, self.global_shape, self.global_timing)
        picker.pack(side="left", padx=(6, 0))
        self.global_env_lbl = tk.StringVar(value="")
        # Under the row, not beside it: beside it the caption pushed the panel
        # past the (fixed-size) window and hid "Apply to all".
        genv_lbl = ttk.Label(bm, textvariable=self.global_env_lbl, foreground="#555",
                             wraplength=420, justify="left")
        genv_lbl.grid(row=3, column=0, columnspan=7, padx=(8, 0), sticky="w")

        def _show_genv(*_):
            on = bool(self.global_env.get())
            self.gsp2.configure(state="normal" if on else "disabled")
            try:
                d1, d2 = float(self.global_db.get()), float(self.global_db2.get())
            except (tk.TclError, ValueError):
                return
            sh = self.global_shape.get() if self.global_shape.get() in LEVEL_SHAPES else "ramp"
            i = self._gl_target
            duration = (self.segments[i]["duration"]
                        if i is not None and 0 <= i < len(self.segments) else None)
            self.global_env_lbl.set(profile_caption(on, sh, d1, d2, self.global_timing.get(),
                                                    duration) if on else "")
            if on:
                genv_lbl.grid()
            else:
                genv_lbl.grid_remove()
        self._refresh_global_caption = _show_genv
        watch_profile(picker, (self.global_env, self.global_db, self.global_db2, self.global_shape,
                               self.global_timing), _show_genv)

        scope_row = ttk.Frame(bm)
        scope_row.grid(row=4, column=0, columnspan=7, sticky="w", pady=(3, 0))
        ttk.Button(scope_row, text="Apply to session...", command=self.edit_session_envelope
                   ).pack(side="left")
        self.scope_var = tk.BooleanVar(value=False)
        self.scope_switch = ttk.Checkbutton(scope_row, text="Use session envelope",
            variable=self.scope_var, command=self.toggle_session_envelope)
        self.scope_switch.pack(side="left", padx=(6, 0))
        self.scope_switch.state(["disabled"])
        self.scope_info = tk.StringVar(value="Global music follows segment levels.")
        ttk.Label(bm, textvariable=self.scope_info, wraplength=480, justify="left").grid(
            row=5, column=0, columnspan=7, sticky="w")

        b2 = ttk.Frame(frm)
        b2.grid(row=5, column=0, columnspan=4, pady=(2, 0))
        self.sess_play = ttk.Button(b2, text="Play session", command=self.play_session)
        self.sess_play.grid(row=0, column=0, padx=2)
        self.gen_btn = ttk.Button(b2, text="Generate audio", command=self.save_session)
        self.gen_btn.grid(row=0, column=1, padx=2)

        b3 = ttk.Frame(frm)
        b3.grid(row=6, column=0, columnspan=4, pady=(2, 0))
        ttk.Button(b3, text="Paste (import)", command=self.import_session).grid(
            row=0, column=0, padx=2)
        ttk.Button(b3, text="Copy (export)", command=self.export_session).grid(
            row=0, column=1, padx=2)
        # Copy/Paste is for moving a session through the clipboard; Save/Load is
        # for keeping one. Doing it by hand meant copying into a text editor and
        # saving from there, which is work the tool should do.
        ttk.Button(b3, text="Save...", command=self.save_session_file).grid(
            row=0, column=2, padx=2)
        ttk.Button(b3, text="Load...", command=self.load_session_file).grid(
            row=0, column=3, padx=2)

        ttk.Label(frm, text="Set the tone and its music on the left, press Play\n"
                            "to check, then + Add -- the segment stores all of it.\n"
                            "Click a segment to load it back and edit it.\n"
                            "GLOBAL music plays under the whole session.",
                  foreground="#888", justify="left").grid(
            row=7, column=0, columnspan=4, sticky="w", pady=(6, 0))

    # ---------------- callbacks ----------------
    def _on_mode(self):
        mode = self.mode.get()
        iso, bowl = mode == "isochronic", mode == "bowl"
        self.duty_scale.state(["!disabled"] if iso else ["disabled"])
        self.duty_lbl.configure(foreground="black" if iso else "#aaa")
        # The stereo offset only exists for isochronic pulses: the other modes
        # already define what each channel carries.
        bowl = mode == "bowl"
        if hasattr(self, "bowl_btn"):
            self.bowl_btn.state(["!disabled"] if bowl else ["disabled"])
        self.sph_scale.state(["!disabled"] if iso else ["disabled"])
        for w in (self.sph_lbl, self.sph_val):
            w.configure(foreground="black" if iso else "#aaa")
        self.carrier_lbl.configure(text="Fundamental (Hz)" if bowl else "Carrier (Hz)")
        self.beat_lbl.configure(text="Warble (Hz)" if bowl else "Beat (Hz)")
        # A measured bowl IS its table of modes: each carries its own frequency
        # and its own beat, so Fundamental and Warble are simply not read. They
        # used to stay active and look as though they did something. (The chakra
        # and Solfeggio buttons are the exception -- they transpose the whole
        # table onto each step rather than replacing the fundamental.)
        measured = bool(getattr(self, "bowl_modes", None)) and bowl
        for w in (self.carrier_spin, self.beat_spin):
            w.state(["disabled"] if measured else ["!disabled"])
        for lbl, base in ((self.carrier_lbl, "Fundamental (Hz)" if bowl else "Carrier (Hz)"),
                          (self.beat_lbl, "Warble (Hz)" if bowl else "Beat (Hz)")):
            lbl.configure(foreground="#aaa" if measured else "black",
                          text=base + (" - from modes" if measured else ""))
        if hasattr(self, "ramp_chk"):
            self.ramp_chk.state(["disabled"] if measured else ["!disabled"])

    def _on_ramp(self):
        self.ramp_spin.configure(state="normal" if self.use_ramp.get() else "disabled")

    def _add_frequency_sequence(self, freqs, labels, title, note=""):
        """Append one segment per frequency, keeping every other left setting.

        A sequence, not a sweep: a bowl does not change pitch while it rings --
        its frequency comes from its geometry -- so a glissando would sound like
        a speeded-up tape rather than like a set of bowls. Each entry is its own
        struck segment that decays before the next.

        Shared by the chakra and Solfeggio buttons: same machinery, different
        tables, so the bowl transposition and the guard rails exist once.
        """
        per = simpledialog.askfloat(
            title,
            f"Duration of EACH of the {len(freqs)} segments, in seconds.\n\n"
            f"{note}"
            f"{', '.join(f'{n} {f:g}Hz' for n, f in zip(labels, freqs))}\n\n"
            f"Every other setting on the left is kept as it is.",
            initialvalue=max(30.0, self._dget(self.duration, 300.0) / len(freqs)),
            minvalue=1.0, maxvalue=3600.0, parent=self.root)
        if per is None:
            return
        keep_carrier = self._dget(self.carrier, 200.0)
        keep_dur = self._dget(self.duration, 300.0)
        # With measured modes loaded, the carrier no longer sets the pitch --
        # the modes do. Transposing them onto each step keeps the bowl's
        # identity (its ratios, decays and beat rates) while moving its
        # fundamental, which is what a set of tuned bowls actually is.
        base_modes = list(self.bowl_modes) if self.bowl_modes else None
        if base_modes:
            f0 = float(base_modes[0][0])
            ks = [f / f0 for f in freqs]
            stretch = max(max(ks), 1.0 / max(min(ks), 1e-9))
            if stretch > 2.0:
                if not messagebox.askyesno(
                        "Large transposition",
                        f"The measured bowl's fundamental is {f0:g} Hz and this "
                        f"series spans {min(freqs):g}-{max(freqs):g} Hz, a factor "
                        f"of {stretch:.1f}.\n\n"
                        f"Past about 2x the measured decays and beats stop "
                        f"describing the real bowl. Continue anyway?"):
                    return
        added = 0
        for idx, name in enumerate(labels):
            self.carrier.set(freqs[idx])
            self.duration.set(per)
            if base_modes:
                self.bowl_modes = transpose_bowl_modes(base_modes, freqs[idx])
            seg = self._current_segment()
            seg["chakra"] = name
            self.segments.append(seg)
            self.seg_list.insert("end", self._seg_label(seg))
            added += 1
        # Put the panel back where the user left it.
        self.carrier.set(keep_carrier)
        self.duration.set(keep_dur)
        if base_modes:
            self.bowl_modes = base_modes
            self._refresh_bowl_label()
        self._update_total()
        self.status.set(f"{added} segments added ({per:g}s each, "
                        f"{added * per / 60:.1f} min total).")

    def add_chakra_sequence(self):
        """One segment per chakra, at the frequencies of the selected tuning."""
        try:
            table = TUNINGS[self.tuning.get()]
        except Exception:
            self.status.set("Pick a tuning first.")
            return
        self._add_frequency_sequence(
            list(table), list(CHAKRAS), "Chakra sequence",
            note=f"Tuning: {self.tuning.get()}\n")

    def add_solfeggio_sequence(self):
        """The nine Solfeggio frequencies, 174 to 963 Hz.

        Labelled by frequency rather than by chakra: 174 and 285 correspond to
        no chakra in any convention, so naming them after one would invent a
        correspondence that does not exist even in the modern mapping.
        """
        self._add_frequency_sequence(
            list(SOLFEGGIO_9), [f"{f:g}Hz" for f in SOLFEGGIO_9],
            "Solfeggio sequence (9)",
            note="Six of these are historical (396-852); 174, 285 and 963 are\n"
                 "modern additions. A composition convention, measured by nothing.\n\n")

    def _set_chakra(self, idx):
        self.carrier.set(TUNINGS[self.tuning.get()][idx])

    # ---------------- session ----------------
    def _dget(self, var, default=0.0, name=None):
        """Read a numeric Tk variable, tolerating an empty field.

        A DoubleVar bound to an Entry raises TclError as soon as the user clears
        the box -- and every button that reads it dies with it, which is what
        made + Add throw instead of adding. Fall back to a sane value, put it
        back in the field so the user sees what was used, and say so.
        """
        try:
            return float(var.get())
        except Exception:
            try:
                var.set(default)
            except Exception:
                pass
            if name:
                self.status.set(f"{name} was empty -- using {default:g}.")
            return float(default)

    def _current_segment(self):
        # Beat level is captured WITH the segment, like carrier and beat: a
        # session that alternates a quiet bed and a foreground cue needs its own
        # balance in each part.
        seg = {"mode": self.mode.get(),
               "carrier": self._dget(self.carrier, 200.0, "Carrier"),
               "beat": self._beat_value(),
               "duration": self._dget(self.duration, 300.0, "Duration"),
               "tone_level": 10.0 ** (self._dget(self.tone_db, 0.0) / 20.0)}
        if self.mode.get() == "isochronic":
            seg["duty"] = self._dget(self.duty, 0.5)
            if abs(self._dget(self.stereo_phase, 0.0)) > 1e-6:
                seg["stereo_phase"] = self._dget(self.stereo_phase, 0.0)
        # The music loaded on the left goes in too. Play previews everything on
        # the left panel, so Add must store everything on the left panel --
        # music was the one exception, which made "tune, listen, add" impossible
        # to finish in one pass.
        if self._dget(self.rot_rpm, 0.0) > 0.05 and self._dget(self.rot_depth, 1.0) > 0.02:
            seg["rot_rpm"] = self._dget(self.rot_rpm, 0.0)
            seg["rot_depth"] = self._dget(self.rot_depth, 1.0)
        # Everything else the left panel offers. Stored only when non-default,
        # so a plain segment stays a short readable line.
        if self.mode.get() == "bowl" and self.bowl_modes:
            seg["bowl_modes"] = [tuple(mm) for mm in self.bowl_modes]
            if getattr(self, "bowl_name", ""):
                seg["bowl_name"] = self.bowl_name
        seg.update(self._panel_level_pair("tone"))
        if self.level_drone.get():
            seg["level_drone"] = True
        if self.level_noise.get():
            seg["level_noise"] = True
        if self._dget(self.drone_level, 0.0) > 0.001:
            seg["drone"] = self._dget(self.drone_level, 0.0)
        if self._dget(self.noise, 0.0) > 0.001:
            seg["noise"] = self._dget(self.noise, 0.0)
            seg["noise_color"] = self.noise_color.get()
        if self._dget(self.duck, 0.0) > 0.001:
            seg["duck"] = self._dget(self.duck, 0.0)
        # Tuning does not change the render (it only feeds the chakra buttons),
        # but storing it means clicking a segment restores the panel exactly as
        # it was left.
        seg["tuning"] = self.tuning.get()
        if getattr(self, "music_path", None):
            seg["music"] = self.music_path
            seg["music_level"] = self._dget(self.music_level, 0.25)
            seg.update(self._panel_level_pair("music"))
            if not self.music_loop_var.get():
                seg["music_loop"] = False
        return seg

    def _seg_label(self, seg):
        b = seg["beat"]
        bs = f"{b[0]:.1f}->{b[1]:.1f}" if isinstance(b, tuple) else f"{b:.1f}"
        # With measured modes the carrier and beat of the main panel are not
        # read at all -- each mode carries its own. Showing them anyway made the
        # line claim "200Hz | 6.0Hz" while the bowl was actually ringing at its
        # own frequencies with its own ramps, so there was no way to tell what
        # was driving the sound.
        bm = seg.get("bowl_modes")
        if bm:
            nm = [normalise_mode(x) for x in bm]
            f0 = nm[0][0]
            forced = sorted({x[6] for x in nm if x[6] in BANDS})
            ramped = sum(1 for x in nm if x[7] > 0)
            det = f"{len(nm)} modes {f0:.0f}Hz+"
            if seg.get("bowl_name"):
                det = f"{seg['bowl_name']}: " + det
            if forced:
                det += " " + "/".join(forced)
            if ramped:
                det += f" {ramped} ramp"
            head = f"{seg['mode'][:4]:4s} | {det}"
        else:
            head = (f"{seg['mode'][:4]:4s} | {seg['carrier']:.0f}Hz | {bs}Hz")
        # Both levels are shown in dB: what matters in a mix is the gap between
        # them, and a gap is only readable on one scale.
        tl = float(seg.get("tone_level", 1.0))
        beat_db = 20.0 * math.log10(max(tl, 1e-6))
        lvl = f" | beat {beat_db:+.0f}dB" if abs(beat_db) > 0.5 else ""
        if seg.get("tone_level2") is not None:       # moving level: both values
            lvl = " | beat " + self._pair_text(beat_db, seg, "tone")
        chk = f" | {seg['chakra']}" if seg.get("chakra") else ""
        rr = float(seg.get("rot_rpm", 0.0))
        rot = f" | rot {rr:.1f}/min" if rr > 0.05 else ""
        # Compact flags for the rest: a segment that uses none of them stays a
        # short line, one that uses them says so.
        extra = ""
        if float(seg.get("drone", 0)) > 0.001:
            extra += f" | drone {float(seg['drone']):.2f}"
        if float(seg.get("noise", 0)) > 0.001:
            extra += f" | {seg.get('noise_color', 'pink')} {float(seg['noise']):.2f}"
        if float(seg.get("duck", 0)) > 0.001:
            extra += f" | duck {float(seg['duck']):.2f}"
        # The global level is shown on EVERY segment as soon as a global music
        # is loaded (the segment's own level, else the session's), and on none
        # when there is no global music -- the line says what will be heard.
        glob = ""
        if getattr(self, "global_music_path", None):
            gl = seg.get("global_level")
            gl = self.global_music_level if gl is None else float(gl)
            glob = f" | global {20 * math.log10(max(gl, 1e-6)):+.0f}dB"
            if self._active_session_envelope() is not None:
                glob = " | global: session envelope"
            elif seg.get("global_level2") is not None:
                glob = " | global " + self._pair_text(20 * math.log10(max(gl, 1e-6)), seg, "global")
        if seg.get("music"):
            ml = float(seg.get("music_level", 0.25))
            # Name as well as level: with several segments carrying different
            # files, a bare dB value does not say WHICH music is on this part.
            name = os.path.basename(str(seg["music"]))
            if len(name) > 22:
                name = name[:19] + "..."
            mus = (f" | music {name} "
                   f"{20.0 * math.log10(max(ml, 1e-6)):+.0f}dB")
            if seg.get("music_level2") is not None:
                mus = f" | music {name} " + self._pair_text(20 * math.log10(max(ml, 1e-6)), seg, "music")
        else:
            mus = ""
        # The segment's own music first, the global bed last: the line reads
        # from what belongs to this segment to what spans the whole session.
        return (f"{head} | {seg['duration']:.0f}s{chk}{lvl}{rot}{extra}{mus}{glob}")

    @staticmethod
    def _pair_text(d1, seg, which):
        """'+0/-20dB tri': first and second level in dB, then the shape."""
        _, k2, ks = LEVEL_KEYS[which]
        d2 = 20.0 * math.log10(max(float(seg[k2]), 1e-6))
        shape = seg.get(ks) or "ramp"
        suffix = " " + seg.get(which + "_timing", DEFAULT_TIMING) if shape in TRAPEZOIDS else ""
        return f"{d1:+.0f}/{d2:+.0f}dB {LEVEL_SHAPE_ABBR.get(shape, 'ramp')}{suffix}"

    def set_global_music(self):
        """The bed under the WHOLE session, on top of any per-segment music.
        Asked for once, at the end, which is when a session is finished."""
        path = filedialog.askopenfilename(
            title="Global music for the whole session",
            initialdir=preset_dir(MUSIC_DIR),
            filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg *.aiff *.aif *.m4a "
                                 "*.aac *.opus *.wma"), ("All files", "*.*")])
        if not path:
            return
        try:
            arr = load_music(path, self.SR)
        except Exception as e:
            messagebox.showerror("Cannot load music", str(e))
            return
        db = simpledialog.askfloat(
            "Global music level",
            f"Level in dB for {os.path.basename(path)}\n\n"
            f"Plays under every segment, on top of any music\n"
            f"the segments already carry. Around -6 dB sits it\n"
            f"behind the tones.",
            initialvalue=-6.0, minvalue=-80.0, maxvalue=0.0, parent=self.root)
        if db is None:
            return
        if self._apply_global_music(path, 10.0 ** (db / 20.0)):
            # A newly chosen global music starts at the same level under every
            # segment; Apply on a segment then changes that one only.
            for s_ in self.segments:
                s_["global_level"] = self.global_music_level
            self._refresh_list(select=self._selected_index())

    def _apply_global_music(self, path, level, announce=True, envelope=None, scope="segments"):
        """Install a global bed from a path and a linear level. Shared by the
        dialog and by session load/import."""
        try:
            arr = load_music(path, self.SR)
        except Exception as e:
            self.status.set(f"Global music missing: {os.path.basename(str(path))} ({e})")
            return False
        db = 20.0 * math.log10(max(level, 1e-6))
        self.global_music = arr
        self.global_music_path = path
        self.global_music_level = level
        self.session_envelope = envelope
        self.session_scope = scope == "session" and envelope is not None
        self._sync_scope()
        self.global_lbl.set(os.path.basename(path))
        self._show_global_target()
        if announce:
            self.status.set(f"Global music: {os.path.basename(path)} at {db:+.0f} dB.")
        return True

    def _selected_index(self):
        """The segment being edited: the listbox selection, or the last one
        clicked if the selection was lost."""
        sel = self.seg_list.curselection()
        if sel:
            return sel[0]
        i = getattr(self, "_sel_index", None)
        return i if (i is not None and 0 <= i < len(self.segments)) else None

    def _session_time(self, key):
        """Crossfade or fade of the session, in s; the default while the field
        is empty or not a nonnegative number (being typed)."""
        var = self.xfade_var if key == "crossfade" else self.fade_var
        try:
            v = float(str(var.get()).strip().replace(",", "."))
        except (ValueError, tk.TclError):
            return SESSION_DEFAULTS[key]
        return v if np.isfinite(v) and v >= 0 else SESSION_DEFAULTS[key]

    def _session_dict(self):
        return {"crossfade": self._session_time("crossfade"), "fade": self._session_time("fade")}

    def _apply_session_options(self, opts):
        for key, var in (("crossfade", self.xfade_var), ("fade", self.fade_var)):
            var.set(f"{opts.get(key, SESSION_DEFAULTS[key]):g}")

    def _session_window(self, i=None, xfade=None):
        xfade = self._session_time("crossfade") if xfade is None else xfade
        starts, _, total = self.tb._timeline(
            [self.tb._n(s["duration"]) for s in self.segments], self.tb._n(xfade))
        return (starts[i] if i is not None and 0 <= i < len(starts) else 0), total

    def _session_offset(self, i, xfade=None):
        """Sample at which segment i starts in the assembled session (same
        crossfade geometry as the renderer)."""
        return self._session_window(i, xfade)[0]

    def _level_for(self, i):
        """Global music level under segment i (its own, else the session's)."""
        if i is not None and 0 <= i < len(self.segments):
            lv = self.segments[i].get("global_level")
            if lv is not None:
                return float(lv)
        return self.global_music_level

    def _show_global_target(self):
        """Put the selected segment's level in the global box and say which
        segment the box is acting on."""
        i = self._selected_index()
        self._gl_target = i
        self.global_db.set(round(20.0 * math.log10(max(self._level_for(i), 1e-6)), 1))
        self.global_target.set(f"(segment {i + 1})" if i is not None else "(default)")
        # The segment's second level and shape too; the session has none.
        seg = self.segments[i] if i is not None and 0 <= i < len(self.segments) else {}
        self.global_timing.set(seg.get("global_timing", DEFAULT_TIMING))
        if seg.get("global_level2") is not None:
            self.global_db2.set(round(20.0 * math.log10(max(float(seg["global_level2"]), 1e-6)), 1))
            self.global_shape.set(seg.get("global_shape") or "ramp")
            self.global_env.set(True)
        else:
            self.global_env.set(False)

    def _global_pair(self):
        """{global_level2, global_shape} from the boxes, or {} when off."""
        if not self.global_env.get():
            return {}
        try:
            db2 = max(-60.0, min(0.0, float(self.global_db2.get())))
        except (tk.TclError, ValueError):
            return {}
        return self._level_pair("global", db2, self.global_shape.get(), self.global_timing.get())

    def _active_session_envelope(self):
        return getattr(self, "session_envelope", None) if getattr(self, "session_scope", False) else None

    def _sync_scope(self):
        if not hasattr(self, "scope_switch"):
            return
        self.scope_switch.state(["!disabled"] if self.session_envelope is not None else ["disabled"])
        self.scope_var.set(bool(self.session_scope))
        if self._active_session_envelope() is None:
            self.scope_info.set("Global music follows segment levels.")
            return
        seconds = self._session_window()[1] / self.SR
        try:
            caption = session_caption(self.session_envelope, seconds).replace("\n", " | ")
        except ValueError as exc:
            caption = str(exc)
        self.scope_info.set(f"Whole session ({seconds:g} s): {caption}")

    def _set_scope(self, use_session):
        self.session_scope = bool(use_session and getattr(self, "session_envelope", None) is not None)
        self._sync_scope()

    def toggle_session_envelope(self):
        self._set_scope(self.scope_var.get())
        self._refresh_list(select=self._selected_index())
        self.status.set("One envelope follows the full global track." if self.session_scope
                        else "Restored the global music levels stored on the segments.")

    def _commit_session_envelope(self, raw):
        env = checked_envelope(raw)
        if self.segments:
            check_envelope_length(env, self._session_window()[1], self.SR)
        self.session_envelope = env
        self._set_scope(True)
        self._refresh_list(select=self._selected_index())
        self.status.set("Applied one envelope across the whole global music track.")

    def edit_session_envelope(self):
        """Edit the global track independently of the selected segment."""
        if not self.global_music_path:
            self.status.set("Choose Set GLOBAL music first.")
            return
        owner = self.root.winfo_toplevel()
        win = tk.Toplevel(owner)
        win.title("Global music — whole session")
        win.transient(owner)
        f = ttk.Frame(win, padding=12)
        f.grid()
        def place(label, widget, row):
            ttk.Label(f, text=label).grid(row=row, column=0, sticky="w", pady=2)
            widget.grid(row=row, column=1, sticky="w", pady=2)
        env = getattr(self, "session_envelope", None)
        def db_string(gain):
            return f"{20 * math.log10(max(gain, _LEVEL_FLOOR)):.6f}".rstrip("0").rstrip(".") or "0"
        def value(v):
            return tk.StringVar(master=win, value=v)
        d1 = value(db_string(env["level"]) if env else self.global_db.get())
        d2 = value(db_string(env["level2"]) if env and "level2" in env else self.global_db2.get())
        enabled = tk.BooleanVar(master=win, value=("level2" in env if env else self.global_env.get()))
        sh = value(env.get("shape", "ramp") if env else self.global_shape.get())
        timing = value(env.get("timing", DEFAULT_TIMING) if env else self.global_timing.get())
        fixed = (("attack_s" in env or "span_s" in env) if env else sh.get() in TRAPEZOIDS)
        ratio = tk.BooleanVar(master=win, value=not fixed)
        base = env or {}
        attack, release = value(base.get("attack_s", 2)), value(base.get("release_s", 2))
        span, anchor = value(base.get("span_s", 5)), value(base.get("anchor", "end"))
        seconds = self._session_window()[1] / self.SR
        ttk.Label(f, text=f"One curve for the entire bed ({seconds:g} s).").grid(
            row=0, columnspan=2, sticky="w", pady=(0, 6))
        spin = lambda parent, var: ttk.Spinbox(parent, textvariable=var, from_=-120, to=0,
                                                increment=1, width=8)
        place("First level (dB)", spin(f, d1), 1)
        ttk.Checkbutton(f, text="Second level (dB)", variable=enabled).grid(row=2, column=0, sticky="w")
        second = spin(f, d2)
        second.grid(row=2, column=1, sticky="w")
        picker, _combo = self._shape_picker(f, enabled, sh, timing, ratio)
        place("Profile", picker, 3)
        clock = ttk.Frame(f)
        for label, v in (("Across session", True), ("Fixed seconds", False)):
            ttk.Radiobutton(clock, text=label, variable=ratio, value=v).pack(side="left")
        place("Timing", clock, 4)
        edges, window = ttk.Frame(f), ttk.Frame(f)
        for parent, items in ((edges, (("Attack (s)", attack), ("Release (s)", release))),
                              (window, (("Duration (s)", span),))):
            for label, var in items:
                ttk.Label(parent, text=label).pack(side="left")
                ttk.Entry(parent, textvariable=var, width=6).pack(side="left", padx=(3, 8))
        ttk.Combobox(window, textvariable=anchor, values=("start", "center", "end"),
                     width=7, state="readonly").pack(side="left")
        info = value("")
        ttk.Label(f, textvariable=info, wraplength=420, justify="left").grid(
            row=6, column=0, columnspan=2, sticky="w", pady=6)
        def read():
            def gain(var):
                db = float(var.get().strip().replace(",", "."))
                if not math.isfinite(db) or not -120 <= db <= 0:
                    raise ValueError("Enter levels between -120 and 0 dB.")
                return 10 ** (db / 20)
            e = {"level": gain(d1)}
            if enabled.get():
                e.update(level2=gain(d2), shape=sh.get())
                if sh.get() in TRAPEZOIDS:
                    if ratio.get():
                        e["timing"] = timing.get()
                    else:
                        e.update(attack_s=attack.get().replace(",", "."),
                                 release_s=release.get().replace(",", "."))
                elif not ratio.get():
                    e.update(span_s=span.get().replace(",", "."), anchor=anchor.get())
            return checked_envelope(e)
        def apply():
            try:
                self._commit_session_envelope(read())
            except ValueError as exc:
                info.set(str(exc))
                return
            win.destroy()
        buttons = ttk.Frame(f)
        buttons.grid(row=7, columnspan=2, sticky="e")
        commit = ttk.Button(buttons, text="Apply to session", command=apply)
        commit.pack(side="left")
        ttk.Button(buttons, text="Cancel", command=win.destroy).pack(side="left", padx=(5, 0))
        def update(*_):
            second.configure(state="normal" if enabled.get() else "disabled")
            for radio in clock.winfo_children():
                radio.state(["!disabled"] if enabled.get() else ["disabled"])
            edges.grid_remove()
            window.grid_remove()
            if enabled.get() and not ratio.get():
                (edges if sh.get() in TRAPEZOIDS else window).grid(row=5, columnspan=2, sticky="w")
            try:
                info.set(session_caption(read(), seconds))
                commit.state(["!disabled"])
            except (ValueError, tk.TclError) as exc:
                info.set(str(exc))
                commit.state(["disabled"])
        watch_profile(picker, (d1, d2, enabled, sh, timing, ratio, attack, release, span, anchor),
                      update)
        win.bind("<Escape>", lambda _: win.destroy())
        win.wait_visibility()
        win.grab_set()
        win.focus_set()

    @staticmethod
    def _set_global_pair(seg, pair):
        seg.pop("global_level2", None)
        seg.pop("global_shape", None)
        seg.pop("global_timing", None)
        seg.update(pair)

    @staticmethod
    def _global_pair_status(pair):
        if not pair:
            return ""
        shape = pair["global_shape"]
        end_db = 20 * math.log10(max(pair["global_level2"], 1e-6))
        if shape in TRAPEZOIDS:
            return f", {shape} {pair.get('global_timing', DEFAULT_TIMING)} (ends {end_db:+.0f} dB)"
        return f", {shape} to {end_db:+.0f} dB"

    def apply_global_to_all(self):
        """Give every segment -- and the session -- the box's level."""
        try:
            db = max(-60.0, min(0.0, float(self.global_db.get())))
        except (tk.TclError, ValueError):
            return
        self.global_music_level = 10.0 ** (db / 20.0)
        pair = self._global_pair()
        self._set_scope(False)
        for s_ in self.segments:
            s_["global_level"] = self.global_music_level
            self._set_global_pair(s_, pair)
        self._refresh_list(select=self._selected_index())
        moving = self._global_pair_status(pair)
        self.status.set(f"Global music at {db:+.0f} dB{moving} under all "
                        f"{len(self.segments)} segments (and as session level).")

    def apply_global_level(self):
        """Apply button: write the box's value to the selected segment, or to
        the session level when no segment is selected."""
        self._global_db_changed(self._selected_index())

    def _global_db_changed(self, target=None):
        """Global dB box: level under segment `target` only, or the session
        level when no segment is targeted."""
        try:
            db = max(-60.0, min(0.0, float(self.global_db.get())))
        except (tk.TclError, ValueError):
            return
        lin = 10.0 ** (db / 20.0)
        pair = self._global_pair()
        was_session = self._active_session_envelope() is not None
        if target is None and was_session:
            self.status.set("Select a segment to apply its level, or use Apply to session.")
            return
        self._set_scope(False)
        if target is not None and 0 <= target < len(self.segments):
            seg = self.segments[target]
            cur = seg.get("global_level")
            same_pair = ({k: seg[k] for k in ("global_level2", "global_shape", "global_timing") if k in seg}
                         == pair)
            if (cur is not None and abs(20.0 * math.log10(max(cur, 1e-6)) - db) < 0.05
                    and same_pair and not was_session):
                return
            seg["global_level"] = lin
            self._set_global_pair(seg, pair)
            self._refresh_list(select=target)
            moving = self._global_pair_status(pair)
            self.status.set(f"Segment {target + 1}: global music at {db:+.0f} dB{moving} "
                            f"(other segments unchanged).")
            return
        self.global_music_level = lin
        self._refresh_list(select=self._selected_index())
        self.status.set(f"Session global level {db:+.0f} dB (segments without a "
                        f"level of their own)."
                        + (" Select a segment, use Apply to all, or Apply to session "
                           "to use the second level." if pair else ""))

    def _global_music_dict(self):
        if getattr(self, "global_music_path", None):
            result = {"music": self.global_music_path, "music_level": self.global_music_level}
            if getattr(self, "session_envelope", None) is not None:
                result.update(scope="session" if self.session_scope else "segments",
                              session_envelope=dict(self.session_envelope))
            return result
        return None

    def _missing_music(self, segs):
        return sorted({os.path.basename(s["music"]) for s in segs
                       if s.get("music") and not os.path.isfile(s["music"])})

    def _forget_global_bed(self):
        self.global_music = None
        self.global_music_path = None
        self.global_music_level = 0.25
        self.session_envelope = None
        self._set_scope(False)
        self.global_lbl.set("(none)")

    def clear_global_music(self):
        self._forget_global_bed()
        # Without a global music a per-segment global level means nothing:
        # removed from every segment, so it disappears from the lines and
        # from the saved .seg.
        for s_ in self.segments:
            s_.pop("global_level", None)
            s_.pop("global_level2", None)
            s_.pop("global_shape", None)
            s_.pop("global_timing", None)
        self._refresh_list(select=self._selected_index())
        self._show_global_target()
        self.status.set("Global music removed (and its level from every segment).")

    # NOTE: no longer wired to a button. Music now travels with the segment,
    # captured by + Add from the left panel; these two remain in case a
    # "change the music of an existing segment without reloading it" button is
    # wanted later.
    def set_segment_music(self):
        sel = self.seg_list.curselection()
        if not sel:
            # This is the step everyone misses: the button acts on a SELECTED
            # segment, and nothing happens if none is highlighted.
            messagebox.showinfo(
                "Select a segment first",
                "Click a line in the session list (it turns blue), then press "
                "this button again.\n\n"
                "This attaches music to that ONE segment.\n"
                "For music across the whole session, use 'Global music...' on "
                "the left instead.")
            self.status.set("Select a segment in the list first.")
            return
        path = filedialog.askopenfilename(initialdir=preset_dir(MUSIC_DIR), filetypes=[
            ("Audio", "*.wav *.mp3 *.flac *.ogg *.aiff *.aif *.m4a *.aac *.opus *.wma"),
            ("All files", "*.*")])
        if not path:
            return
        if not os.path.isfile(path):
            messagebox.showerror("Cannot load music", f"File not found: {path}")
            return
        i = sel[0]
        # Ask for this segment's own level instead of silently copying the
        # global one: the whole point of per-segment music is that each part
        # can sit at a different balance against its beat.
        seg = self.segments[i]
        cur_db = 20.0 * math.log10(max(float(seg.get(
            "music_level", self._dget(self.music_level, 0.25))), 1e-6))
        beat_db = 20.0 * math.log10(max(float(seg.get("tone_level", 1.0)), 1e-6))
        db = simpledialog.askfloat(
            "Music level for this segment",
            f"Level in dB for {os.path.basename(path)}\n\n"
            f"This segment's beat sits at {beat_db:+.0f} dB.\n"
            f"Music 15-25 dB above the beat gives the\n"
            f"'meditation track' balance, where the beat\n"
            f"is present but never heard as a tone.",
            initialvalue=round(cur_db, 1), minvalue=-40.0, maxvalue=0.0,
            parent=self.root)
        if db is None:
            return
        seg["music"] = path
        seg["music_level"] = 10.0 ** (db / 20.0)
        self._refresh_list(select=i)
        self.status.set(f"Music {os.path.basename(path)} on segment {i + 1} "
                        f"at {db:+.0f} dB ({db - beat_db:+.0f} dB vs its beat).")

    def clear_segment_music(self):
        sel = self.seg_list.curselection()
        if not sel:
            return
        i = sel[0]
        self.segments[i].pop("music", None)
        self.segments[i].pop("music_level", None)
        self._refresh_list(select=i)
        self.status.set(f"Music removed from segment {i + 1}.")

    def add_segment(self):
        seg = self._current_segment()
        if getattr(self, "global_music_path", None):
            seg["global_level"] = self.global_music_level
        self.segments.append(seg)
        self.seg_list.insert("end", self._seg_label(seg))
        self._update_total()
        had = seg.get("music")
        if had:
            # The music now lives in the segment; clearing the panel makes that
            # visible and stops the next segment inheriting it silently.
            self._clear_music(announce=False)
            self.status.set(f"Segment {len(self.segments)} added with "
                            f"{os.path.basename(had)} - panel cleared for the next.")
        else:
            self.status.set(f"Segment {len(self.segments)} added (no music).")

    def remove_segment(self):
        sel = self.seg_list.curselection()
        if not sel:
            return
        i = sel[0]
        self.seg_list.delete(i)
        self.segments.pop(i)
        self._update_total()

    def clear_segments(self):
        self.seg_list.delete(0, "end")
        self.segments = []
        self._update_total()

    def _refresh_list(self, select=None):
        self.seg_list.delete(0, "end")
        for s in self.segments:
            self.seg_list.insert("end", self._seg_label(s))
        if select is not None:
            self.seg_list.selection_set(select)
            self.seg_list.see(select)
        self._update_total()

    def _update_total(self):
        self._sync_scope()
        if hasattr(self, "_refresh_global_caption"):
            self._refresh_global_caption()
        if not self.segments:
            self.total_lbl.set("Total: 0:00")
            return
        tot = self._session_window()[1] / self.SR
        tot = max(0, int(round(tot)))
        h, rem = divmod(tot, 3600)
        m, s = divmod(rem, 60)
        self.total_lbl.set(f"Total: {h}:{m:02d}:{s:02d}" if h else f"Total: {m}:{s:02d}")

    def move_segment(self, delta):
        sel = self.seg_list.curselection()
        if not sel:
            return
        i = sel[0]
        j = i + delta
        if not 0 <= j < len(self.segments):
            return
        self.segments[i], self.segments[j] = self.segments[j], self.segments[i]
        self._refresh_list(select=j)

    def _load_segment(self, _event=None):
        """Double-click: load the selected segment back into the controls."""
        sel = self.seg_list.curselection()
        if not sel:
            return
        self._sel_index = sel[0]
        self._gl_target = sel[0]
        self._music_removed = False
        seg = self.segments[sel[0]]
        self.mode.set(seg["mode"])
        self.carrier.set(seg["carrier"])
        self.duration.set(seg["duration"])
        b = seg["beat"]
        if isinstance(b, tuple):
            self.use_ramp.set(True)
            self.beat.set(b[0])
            self.beat_end.set(b[1])
        else:
            self.use_ramp.set(False)
            self.beat.set(b)
        if seg["mode"] == "isochronic":
            self.duty.set(seg.get("duty", 0.5))
            self.stereo_phase.set(seg.get("stereo_phase", 0.0))
        # Levels and music come back too: showing half a segment and letting
        # Update rewrite it from the visible half is how settings got lost.
        self.tone_db.set(20.0 * math.log10(max(float(seg.get("tone_level", 1.0)), 1e-6)))
        self._load_level_pair("tone", seg)
        self.rot_rpm.set(float(seg.get("rot_rpm", 0.0)))
        self.rot_depth.set(float(seg.get("rot_depth", 1.0)))
        self.bowl_modes = [tuple(mm) for mm in seg.get("bowl_modes", [])]
        self.bowl_name = str(seg.get("bowl_name", ""))
        self._refresh_bowl_label()
        self.level_drone.set(bool(seg.get("level_drone", False)))
        self.level_noise.set(bool(seg.get("level_noise", False)))
        self.drone_level.set(float(seg.get("drone", 0.0)))
        self.noise.set(float(seg.get("noise", 0.0)))
        self.noise_color.set(seg.get("noise_color", "pink"))
        self.duck.set(float(seg.get("duck", 0.0)))
        self._show_global_target()
        if seg.get("tuning") in TUNINGS:
            self.tuning.set(seg["tuning"])
        if seg.get("music"):
            self._set_music_from_path(seg["music"], announce=False)
            self.music_db.set(20.0 * math.log10(
                max(float(seg.get("music_level", 0.25)), 1e-6)))
            self._load_level_pair("music", seg)
            self.music_loop_var.set(seg.get("music_loop", True) is not False)
        else:
            self._clear_music(announce=False)
            self.music_loop_var.set(True)
            self._load_level_pair("music", {})
        self._on_mode()
        self._on_ramp()
        self.status.set(f"Segment {sel[0] + 1} loaded - edit then Update, "
                        f"or - Del to remove it.")

    def update_segment(self):
        """Replace the selected segment with the current control values."""
        i = self._selected_index()
        if i is None:
            self.status.set("Select a segment to update.")
            return
        # Keep what the controls do not carry. _current_segment() only knows
        # mode/carrier/beat/duration/level, so replacing wholesale silently
        # dropped the music attached with the button: updating any segment
        # erased its file, and the session then played only whichever music
        # had survived.
        old = self.segments[i]
        seg = self._current_segment()
        keep = {}
        # The panel's music and its level win: the segment was loaded into the
        # panel, so a level lowered after listening must be stored. Keeping the
        # old music_level unconditionally (as before) silently discarded it.
        # The old music survives only if the panel has none and it was not
        # removed on purpose with the X button.
        if ("music" not in seg and "music" in old
                and not getattr(self, "_music_removed", False)):
            keep["music"] = old["music"]
            keep["music_level"] = old.get("music_level", 0.25)
            for k in ("music_level2", "music_shape", "music_timing"):
                if k in old:
                    keep[k] = old[k]
            if old.get("music_loop", True) is False:
                keep["music_loop"] = False
        for k in ("global_level", "global_level2", "global_shape", "global_timing"):
            if k in old:                   # set with Apply, not by the panel
                keep[k] = old[k]
        seg.update(keep)
        self.segments[i] = seg
        self._refresh_list(select=i)
        kept = " (music kept)" if "music" in keep else ""
        self.status.set(f"Segment {i + 1} updated.{kept}")

    def save_session_file(self):
        """Write the whole session to a readable .seg file."""
        if not self.segments:
            self.status.set("Nothing to save -- add a segment first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save session", defaultextension=".seg",
            filetypes=[("Session", "*.seg"), ("Text", "*.txt")],
            initialdir=preset_dir(SESSION_DIR),
            initialfile="session.seg")
        if not path:
            return
        # Build the text BEFORE opening the file: open(path, "w") truncates at
        # once, so a failure while formatting would leave a 0-byte file behind.
        try:
            body = segments_to_text(self.segments, self._global_music_dict(),
                                    self._session_dict()) + "\n"
        except Exception as e:
            self.status.set(f"Could not format the session: {e}")
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(body)
            self.status.set(f"Saved {len(self.segments)} segment(s) to "
                            f"{os.path.basename(path)}")
        except Exception as e:
            self.status.set(f"Could not save: {e}")

    def load_session_file(self):
        """Read a .seg file, replacing the current session."""
        path = filedialog.askopenfilename(
            title="Load session",
            filetypes=[("Session", "*.seg *.txt"), ("All files", "*.*")],
            initialdir=preset_dir(SESSION_DIR))
        if not path:
            return
        try:
            file_txt = open(path, encoding="utf-8").read()
            raw = parse_segments(file_txt)
        except Exception as e:
            self.status.set(f"Could not read: {e}")
            return
        # Music paths are resolved against the .seg's own folder too, so a
        # session shipped with its sounds next to it opens anywhere.
        seg_dir = os.path.dirname(os.path.abspath(path))
        for s_ in raw:
            if isinstance(s_, dict) and s_.get("music"):
                s_["music"] = resolve_music(s_["music"], seg_dir)
        try:
            gm = parse_global_music(file_txt)
            sess = parse_session_options(file_txt)
        except ValueError as e:
            self.status.set(f"Could not read: {e}")
            return
        if not raw:
            self.status.set("No usable segment in that file.")
            return
        append = False
        if self.segments:
            ans = messagebox.askyesnocancel(
                "Add to the session?",
                f"{len(raw)} segment(s) in {os.path.basename(path)}.\n\n"
                f"Yes  - add them after the {len(self.segments)} already here\n"
                f"No   - replace the session\n"
                f"Cancel - do nothing")
            if ans is None:
                return
            append = bool(ans)
        if not append:
            self.segments = []
            self.seg_list.delete(0, "end")
        bad = 0
        for s in raw:
            try:
                self.segments.append(validate_segment(dict(s)))
                self.seg_list.insert("end", self._seg_label(self.segments[-1]))
            except Exception:
                bad += 1
        if not append:
            self._apply_session_options(sess)
        self._update_total()
        note = self._restore_global(gm, append, seg_dir)
        miss = self._missing_music(self.segments)
        self.status.set(f"{len(self.segments)} segment(s) in the session after "
                        f"loading {os.path.basename(path)}"
                        + (f" ({bad} skipped)" if bad else "") + note
                        + (f" -- music not found: {', '.join(miss)} "
                           f"(put it in Brainwave_Presets/Music)" if miss else ""))

    def _restore_global(self, gm, append, base_dir=None):
        """Bring back the global bed stored in a session. When ADDING to a
        session that already has one, the current bed wins: the pieces are
        being assembled into it, not the other way round."""
        if append and getattr(self, "global_music_path", None):
            return " (its global music ignored: this session already has one)" if gm else ""
        if not append and getattr(self, "global_music_path", None):
            self._forget_global_bed()
            self._refresh_list(select=self._selected_index())
            self._show_global_target()
        if not gm:
            return ""
        p = resolve_music(gm["music"], base_dir)
        if self._apply_global_music(p, gm["music_level"], announce=False,
                                   envelope=gm.get("session_envelope"), scope=gm.get("scope", "segments")):
            self._refresh_list(select=self._selected_index())   # show the levels
            return f" + global music {os.path.basename(p)}"
        return f" -- global music not found: {os.path.basename(p)}"

    def import_session(self):
        self._text_dialog(
            "Paste a session (Python 'segments' list)", "", self._apply_import)

    def _apply_import(self, text):
        try:
            raw = parse_segments(text)
            segs = [validate_segment(s) for s in raw]
            gm = parse_global_music(text)
            sess = parse_session_options(text)
            if not segs:
                raise ValueError("The list is empty.")
        except Exception as e:
            messagebox.showerror("Import failed", str(e))
            return False
        # Append or replace, when there is something to lose. Building a long
        # session out of shorter saved pieces is the obvious use, and a paste
        # that always wiped the list made it impossible.
        append = False
        if self.segments:
            ans = messagebox.askyesnocancel(
                "Add to the session?",
                f"{len(segs)} segment(s) pasted.\n\n"
                f"Yes  - add them after the {len(self.segments)} already here\n"
                f"No   - replace the session\n"
                f"Cancel - do nothing")
            if ans is None:
                return False
            append = bool(ans)
        if not append:
            self.clear_segments()
        for s in segs:
            self.segments.append(s)
            self.seg_list.insert("end", self._seg_label(s))
        if not append:
            self._apply_session_options(sess)
        self._update_total()
        note = self._restore_global(gm, append)
        miss = self._missing_music(segs)
        self.status.set(f"{len(segs)} segment(s) "
                        f"{'added' if append else 'imported'} "
                        f"({len(self.segments)} total){note}"
                        + (f" -- music not found: {', '.join(miss)}" if miss else ""))
        return True

    def export_session(self):
        if not self.segments:
            messagebox.showinfo("Empty session", "No segment to export.")
            return
        self._text_dialog("Copy the session (Ctrl+C)",
                          segments_to_text(self.segments, self._global_music_dict(),
                                           self._session_dict()), None)

    def _text_dialog(self, title, initial, on_ok):
        win = tk.Toplevel(self.root)
        win.title(title)
        win.transient(self.root)
        win.minsize(420, 240)
        # Pack order matters: the buttons and the horizontal bar are packed
        # BEFORE the text, from the bottom, so they stay visible when the
        # window shrinks. The text then takes everything left, and follows the
        # window when it grows -- it used to keep its initial size, leaving the
        # new space empty around it.
        bar = ttk.Frame(win)
        bar.pack(side="bottom", pady=(4, 8))
        hsb = ttk.Scrollbar(win, orient="horizontal")
        hsb.pack(side="bottom", fill="x", padx=8)
        # wrap="none" keeps one segment per line, so long bowl_modes lines need
        # a horizontal scrollbar -- ScrolledText only provides the vertical one.
        txt = scrolledtext.ScrolledText(win, width=100, height=20, wrap="none",
                                        xscrollcommand=hsb.set)
        hsb.configure(command=txt.xview)
        txt.pack(side="top", fill="both", expand=True, padx=8, pady=(8, 0))
        txt.insert("1.0", initial)
        if on_ok is not None:
            def ok():
                if on_ok(txt.get("1.0", "end")):
                    win.destroy()
            ttk.Button(bar, text="Import", command=ok).pack(side="left", padx=4)
            txt.focus_set()
        ttk.Button(bar, text="Close", command=win.destroy).pack(side="left", padx=4)

    # ---------------- background generation (no GUI freeze) ----------------
    AUDIO_TYPES = [("WAV", "*.wav"), ("FLAC", "*.flac"), ("OGG", "*.ogg"),
                   ("MP3", "*.mp3"), ("All files", "*.*")]

    def _set_busy(self, busy):
        for b in (self.play_btn, self.save_btn, self.sess_play, self.gen_btn):
            b.state(["disabled"] if busy else ["!disabled"])

    def _cancel_job(self):
        if getattr(self, "_cancel_ev", None) is not None:
            self._cancel_ev.set()

    def _start_stream_job(self, segments, path, global_window=None):
        """Stream `segments` to `path` in a worker thread, with progress + cancel.
        Non-WAV extensions are written to a temp WAV then converted (ffmpeg)."""
        opts = dict(noise=self._dget(self.noise, 0.0),
                    noise_color=self.noise_color.get(),
                    drone=self._dget(self.drone_level, 0.0),
                    fade=self._session_time("fade") if len(segments) > 1
                    else min(self._session_time("fade"), 2.0),
                    xfade=self._session_time("crossfade"),
                    # The session bed is the GLOBAL music, not the left panel:
                    # the left panel now belongs to whichever segment is being
                    # edited, and each segment carries its own music inside it.
                    music=self.global_music,
                    music_level=self.global_music_level,
                    global_envelope=self._active_session_envelope(), global_window=global_window,
                    duck=self._dget(self.duck, 0.0),
                    rot_rpm=self._dget(self.rot_rpm, 0.0),
                    rot_depth=self._dget(self.rot_depth, 1.0),
                    level_drone=self.level_drone.get(),
                    level_noise=self.level_noise.get())
        self._cancel_ev = threading.Event()
        self._resq = queue.Queue()
        self._prog = (0, 1)
        self.pbar.configure(mode="determinate", value=0)
        self.pframe.grid()
        self._set_busy(True)

        def work():
            tmp = None
            try:
                wav = path
                if not path.lower().endswith(".wav"):
                    tmp = tempfile.mktemp(suffix=".wav",
                                          dir=os.path.dirname(path) or None)
                    wav = tmp
                res = self.tb.stream_session(
                    segments, wav,
                    progress=lambda d, t: setattr(self, "_prog", (d, t)),
                    cancel=self._cancel_ev, **opts)
                if res is None:
                    self._resq.put(("cancelled", None))
                    return
                if tmp is not None:
                    convert_audio(tmp, path)
                self._resq.put(("saved", path))
            except Exception as e:
                self._resq.put(("error", str(e)))
            finally:
                if tmp is not None:
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass

        threading.Thread(target=work, daemon=True).start()
        self.root.after(120, self._poll_job)

    def _start_play_build(self):
        """Build the session preview audio in a worker thread (indeterminate bar)."""
        segments = [dict(s) for s in self.segments]
        opts = dict(noise=self._dget(self.noise, 0.0),
                    noise_color=self.noise_color.get(),
                    drone=self._dget(self.drone_level, 0.0), fade=self._session_time("fade"),
                    xfade=self._session_time("crossfade"),
                    # The session bed is the GLOBAL music, not the left panel:
                    # the left panel now belongs to whichever segment is being
                    # edited, and each segment carries its own music inside it.
                    # "Hear global music" can leave it out of this preview.
                    music=self.global_music if self.hear_global.get() else None,
                    music_level=self.global_music_level,
                    global_envelope=self._active_session_envelope(),
                    duck=self._dget(self.duck, 0.0),
                    rot_rpm=self._dget(self.rot_rpm, 0.0),
                    rot_depth=self._dget(self.rot_depth, 1.0),
                    level_drone=self.level_drone.get(),
                    level_noise=self.level_noise.get())
        self._cancel_ev = None
        self._resq = queue.Queue()
        self._prog = (0, 0)
        self.pbar.configure(mode="indeterminate")
        self.pbar.start(12)
        self.pframe.grid()
        self._set_busy(True)
        self.status.set("Building session preview...")

        def work():
            try:
                audio = self.tb.build_session(segments, **opts)
                self._resq.put(("play", audio))
            except Exception as e:
                self._resq.put(("error", str(e)))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(120, self._poll_job)

    def _poll_job(self):
        d, t = self._prog
        if t:
            self.pbar.configure(value=100.0 * d / t)
            self.status.set(f"Generating... {d / self.SR:.0f} / {t / self.SR:.0f} s")
        try:
            kind, val = self._resq.get_nowait()
        except queue.Empty:
            self.root.after(120, self._poll_job)
            return
        self.pbar.stop()
        self.pframe.grid_remove()
        self._set_busy(False)
        if kind == "saved":
            self.status.set(f"Saved: {val}")
        elif kind == "cancelled":
            self.status.set("Generation cancelled.")
        elif kind == "play":
            audio = val
            # Same rule as the single preview and the export: attenuate only on
            # clipping, never rescale a mix the user has balanced.
            m = float(np.max(np.abs(audio)))
            scale = (0.9 / m) if m > 0.9 else 1.0
            data = np.ascontiguousarray((audio * scale * 32767).astype(np.int16))
            pygame.mixer.stop()
            self._snd = pygame.sndarray.make_sound(data)
            self._snd.play()
            self.status.set(f"Playing session: {len(self.segments)} segments, "
                            f"{len(audio) / self.SR:.0f}s")
        else:
            self.status.set("Error.")
            messagebox.showerror("Error", val)

    def play_session(self):
        if not self.segments or not self._need_audio():
            return
        self._start_play_build()

    def save_session(self):
        if not self.segments:
            messagebox.showinfo("Empty session", "Add some segments first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".wav", filetypes=self.AUDIO_TYPES,
            initialdir=preset_dir(AUDIO_OUT_DIR), initialfile="session.wav")
        if not path:
            return
        self._start_stream_job([dict(s) for s in self.segments], path)

    # ---------------- single ----------------
    def _beat_value(self):
        if self.use_ramp.get():
            return (self._dget(self.beat, 6.0, "Beat"),
                    self._dget(self.beat_end, 10.0, "Ramp to"))
        return self._dget(self.beat, 6.0, "Beat")

    def _render(self, duration):
        # Same guards as _current_segment: Play must not die because a field is
        # momentarily empty while the user is typing in it.
        return self.tb.render(
            self.mode.get(), self._dget(self.carrier, 200.0, "Carrier"),
            self._beat_value(), duration,
            duty=self._dget(self.duty, 0.5), noise=self._dget(self.noise, 0.0),
            noise_color=self.noise_color.get(),
            drone=self._dget(self.drone_level, 0.0), fade=min(self._session_time("fade"), 2.0),
            music=self.music, music_level=self._dget(self.music_level, 0.25),
            duck=self._dget(self.duck, 0.0),
            tone_level=10.0 ** (self._dget(self.tone_db, 0.0) / 20.0),
            stereo_phase=self._dget(self.stereo_phase, 0.0),
            rot_rpm=self._dget(self.rot_rpm, 0.0),
            rot_depth=self._dget(self.rot_depth, 1.0),
            level_drone=self.level_drone.get(),
            level_noise=self.level_noise.get(),
            bowl_modes=self.bowl_modes,
            music_loop=self.music_loop_var.get(),
            **self._render_pairs())

    def _render_pairs(self):
        """Second levels and shapes of the panel, as render() arguments."""
        return {**self._panel_level_pair("tone"), **self._panel_level_pair("music")}

    def _set_music_from_path(self, path, announce=True):
        """Load a file into the left panel. Shared by the dialog and by segment
        recall, so selecting a segment restores its music without asking."""
        try:
            self.music = load_music(path, self.SR)
        except Exception as e:
            if announce:
                messagebox.showerror("Cannot load music", str(e))
            else:
                self.status.set(f"Music file missing: {os.path.basename(path)}")
            return False
        self.music_path = path
        self.music_name.set(os.path.basename(path))
        if announce:
            self.status.set(f"Music loaded: {os.path.basename(path)} "
                            f"({len(self.music) / self.SR:.0f}s). Set its level, "
                            f"Play to check, then + Add.")
        return True

    def _clear_music(self, announce=True):
        self.music = None
        self.music_path = None
        self.music_name.set("(none)")
        if announce:
            self.status.set("Music removed.")

    def load_music_file(self):
        path = filedialog.askopenfilename(initialdir=preset_dir(MUSIC_DIR), filetypes=[
            ("Audio", "*.wav *.mp3 *.flac *.ogg *.aiff *.aif *.m4a *.aac *.opus *.wma"),
            ("All files", "*.*")])
        if path:
            self._set_music_from_path(path)

    def clear_music(self):
        # Remember that the user removed it: Update must then drop the
        # segment's music instead of restoring it.
        self._clear_music()
        self._music_removed = True

    def play(self):
        if not self._need_audio():
            return
        try:
            _d = self._dget(self.duration, 300.0, "Duration")
            dur = min(_d, 12.0) if self.loop.get() else _d
            audio = self._render(dur)
            # The global music under this segment, at the level it will have
            # in the session (its own level if ticked, else the session's).
            if self.hear_global.get() and self.global_music is not None:
                i = self._selected_index()
                gm = _MusicStream(self.global_music, 1.0, self.SR)
                # Start the bed where it will be when this segment plays in the
                # session, not at its beginning: in the session the global music
                # runs on without restarting at each segment.
                offset, total = self._session_window(i)
                gm.pos = offset % gm.n
                sel = (self.segments[i] if i is not None and 0 <= i < len(self.segments)
                       else {})
                env = self._active_session_envelope()
                if env is None:
                    gain = segment_gain(sel, "global", self._level_for(i), len(audio))
                else:
                    total = total or self.tb._n(_d)
                    check_envelope_length(env, total, self.SR)
                    gain = session_gain(env, self.SR, total, offset, len(audio))
                audio = audio + self.tb._gain(gm.read(len(audio)), gain)
            # Do NOT normalise to peak here. Peak normalisation rescales the
            # whole mix, so lowering the beat by 20 dB and then dividing by the
            # new peak restores the original balance: the preview sounded
            # identical whatever Beat level was set, while the exported file was
            # correct. Only pull the level down if the mix actually clips.
            m = float(np.max(np.abs(audio)))
            scale = (0.9 / m) if m > 0.9 else 1.0
            if scale < 1.0:
                self.status.set(f"Peak {20 * math.log10(m):+.1f} dBFS -> "
                                f"attenuated to avoid clipping")
            data = np.ascontiguousarray((audio * scale * 32767).astype(np.int16))
            pygame.mixer.stop()
            self._snd = pygame.sndarray.make_sound(data)
            self._snd.play(loops=-1 if self.loop.get() else 0)
            # A level with a shape runs over what Play renders: with Loop, the
            # 12 s preview, not the whole segment (3.11.2).
            sel_seg = (self.segments[self._selected_index()]
                       if self._selected_index() is not None else {})
            squeezed = (self.loop.get() and _d > dur
                        and (any(self.lvl_env[w].get() for w in ("tone", "music"))
                             or (self.hear_global.get() and self.global_music is not None
                                 and self._active_session_envelope() is None
                                 and sel_seg.get("global_level2") is not None)))
            self.status.set(f"Playing... {self.mode.get()} | "
                            f"{self._dget(self.carrier, 200.0):.0f} Hz"
                            + (" | level shapes squeezed into the 12 s preview"
                               if squeezed else ""))
        except Exception as e:
            self.status.set(f"Playback error: {e}")

    def stop(self):
        if self.audio_ok:
            pygame.mixer.stop()
        self.status.set("Stopped.")

    def save(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".wav", filetypes=self.AUDIO_TYPES,
            initialdir=preset_dir(AUDIO_OUT_DIR),
            initialfile=f"{self.mode.get()}_"
                        f"{int(self._dget(self.carrier, 200.0))}Hz.wav")
        if not path:
            return
        try:
            seg = self._current_segment()
            # The global row belongs to the selected segment, not to the left
            # panel. Single Export must use the applied curve just like Play.
            i = self._selected_index()
            if self.global_music is not None and i is not None:
                src = self.segments[i]
                for key in ("global_level", "global_level2", "global_shape", "global_timing"):
                    if key in src:
                        seg[key] = src[key]
            seg = validate_segment(seg)
        except Exception as e:
            messagebox.showerror("Invalid settings", str(e))
            return
        window = (self._session_window(i) if self.global_music is not None
                  and self.segments and self._active_session_envelope() is not None else None)
        self._start_stream_job([seg], path, global_window=window)


def main():
    root = tk.Tk()
    BrainwaveStudio(root)
    root.mainloop()


if __name__ == "__main__":
    main()
