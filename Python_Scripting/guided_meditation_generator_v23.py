#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Guided Meditation Generator - VERSION 23 - GPT_COND_LEN + REVERB + GATE + PAN + LIMITER
============================================================================
- NEW v23: {} block extended to 14 values — gpt_cond_len, gpt_cond_chunk_len,
           sound_norm_refs added (XTTS cloning quality params).
           [] block extended to 16 values — reverb, noise_gate, pan, limiter
           added (audio processing pipeline).
- v22: [parallel, offset=Xs] / [/parallel] blocks — two or more voices
       generated independently and mixed via pydub.overlay(). Each voice
       track supports the full {N,...} / [N,...] / [pause=Xs] syntax.
       offset= is a comma-separated list of absolute start times for voices
       2, 3, 4, ... (e.g. offset=1s,5s).
- v21: repetition_penalty and length_penalty now configurable in {} block.
       {} block extended from 9 to 11 values (retro-compatible : 0 = defaut).
- v20: Inline XTTS params in curly-brace block {N, seed, trim_start, trim_end,
       fade_in, fade_out, temp, top_k, top_p}  — auto-detected, no ambiguity
       with audio brackets [ ].  Both syntaxes coexist.
- v19: Per-voice global XTTS params (multi-line blocks)
- v18: trim_start/end, fade_in/out, temperature, top_k, top_p configurable
- v16: seed=value for full reproducibility

Usage: python guided_meditation_generator_v22.py script.txt output.wav voice1.wav [voice2.wav ...] [music...]

Command for two voices, an ambient music and 2 punctual songs:

        You need to do under ~/XTTS/ : conda activate xtts before using this command

    python ~/XTTS/Python_Scripting/guided_meditation_generator_v22.py \\
               ~/XTTS/Prompts/prompt.txt \\
               ~/XTTS/Output_Song_files/output.wav \\
               ~/XTTS/Cloning_Voices/voice1.wav \\
               ~/XTTS/Cloning_Voices/voice2.wav \\
               ~/XTTS/Ambient_Musics/forest.wav \\
               ~/XTTS/Punctual_Sounds/bell1.wav \\
               ~/XTTS/Punctual_Sounds/bell2.wav

TWO bracket formats in the text file:

  1) AUDIO bracket (1 to 16 values):
     [N, LANG, speed, vol, eq_low, eq_mid, eq_high, hp, lp, NR, comp, de-ess, reverb, noise_gate, pan, limiter]
      N  lang  spd   dB    lows   mids     highs   hp  lp   NR  comp  ds      wet     dB          L/R  0|1

    N means the number of the voice

    By default :
    'speed': 0.90,            # playback speed (rubberband)
    'volume': +3,             # voice volume boost in dB (files are often quiet)
    'eq_low': -2,             # 80-300 Hz  (reduce rumble)
    'eq_mid': +3,             # 300-3000 Hz (boost presence)
    'eq_high': -4,            # 3000-8000 Hz (cut artifacts, keep clarity)
    'highpass': 90,           # first-order: -3 dB at 90 Hz, 6 dB/octave below
    'lowpass': 8000,          # first-order: on a 24 kHz render a treble tilt, -2.3 dB
                              # at 4 kHz and -4.9 dB at 8 kHz, not a cut; 0 = off
    'noise_reduction': 0.5,   # noise reduction strength (0=off, 2=aggressive)
    'compression': 0.4,       # dynamic compression (0=off, 2=heavy)
    'deesser': 0.3,           # de-esser strength (0=off, 1=max)
    'reverb': 0.0,            # reverb wet level (0=off, 1=max) — via ffmpeg aecho
    'noise_gate': 0,          # noise gate threshold in dB (0=off, e.g. -40) — via ffmpeg agate
    'pan': 0.0,               # stereo pan (-1.0=left, 0=center, +1.0=right)
    'limiter': 0,             # output limiter (0=off, 1=on) — prevents clipping
    'language': 'fr'          # XTTS language code

     you can also do: [N, LANG, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    LANG is optional (FR, EN, ES, DE, IT, PT, PL, TR, RU, NL, CS, AR, ZH-CN, HU, KO, JA, HI)

  2) XTTS-PARAMS block (curly braces, 9 OR 11 values — rétro-compatible):

     9 values (v20 format — still valid):
     {N, seed, trim_start, trim_end, fade_in, fade_out, temp, top_k, top_p}

     11 values (v21/v22 format — still valid):
     {N, seed, trim_start, trim_end, fade_in, fade_out, temp, top_k, top_p, rep_pen, len_pen}

     14 values (v23 format — adds gpt_cond_len, gpt_cond_chunk_len, sound_norm_refs):
     {N, seed, trim_start, trim_end, fade_in, fade_out, temp, top_k, top_p, rep_pen, len_pen, gpt_cond_len, gpt_cond_chunk_len, sound_norm_refs}
      N   seed  trim_ms    trim_ms    ms       ms       0-1   int   0-1    float    float     int(s)          int(s)              0|1

       Value 0 meaning ({N, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}) :

       seed               -> 0 is a valid seed; none leaves RNGs unseeded
       trim_start         -> 0 ms (no trim)
       trim_end           -> 0 ms (no trim)
       fade_in            -> 0 ms (no fade)
       fade_out           -> 0 ms (no fade)
       temperature        -> keep default (0 is invalid for XTTS)
       top_k              -> keep default
       top_p              -> keep default
       rep_pen            -> keep default
       len_pen            -> keep default
       gpt_cond_len       -> keep default (30s)  — seconds of reference WAV used for cloning
       gpt_cond_chunk_len -> keep default (4s)   — GPT conditioning chunk size
       sound_norm_refs    -> keep default (False) — normalise reference WAV before cloning

  3) PARALLEL block (NEW in v22):

     [parallel]                    -> all voices start simultaneously (offset=0)
     [parallel, offset=1.5s]       -> every non-first voice starts 1.5s after voice 1
     ...voice lines with {N} / [N,...] / text / [pause=Xs] ...
     [/parallel]

     - Inside the block, {N,...} and [N,...] switch the active voice track.
     - Each voice track is generated independently, then mixed via overlay().
     - The resulting mixed segment is inserted into the main timeline as one block.
     - All existing parameters ({}, [], [pause=]) work identically inside a parallel block.
     - The total duration of the block = duration of the longest voice track.

     Example:
       [parallel, offset=1s]
       {1, 42, 110, 255, 150, 300, 0.65, 50, 0.85, 5.0, 1.0}
       [1, FR, 0.85, +1, -5, +1, -1, 90, 9000, 0.3, 0.4, 0.2]
       La voix principale dit quelque chose posément.
       {2, 42, 60, 339, 150, 300, 0.60, 40, 0.80, 5.0, 1.0}
       [2, FR, 0.90, -4, -5, +1, -1, 90, 9000, 0.3, 0.4, 0.2]
       Et la deuxième voix murmure autre chose en même temps.
       [/parallel]

Typical usage (both brackets together):
  {1, 42, 110, 255, 150, 300, 0.65, 50, 0.85, 5.0, 1.0}        <- XTTS params voice 1 (v21)
  [1, FR, 0.85, +1, -5, +1, -1, 90, 9000, 0.3, 0.4, 0.2]       <- audio params voice 1

  {2, 42, 60, 339, 150, 300, 0.60, 40, 0.80, 6.0, 0.9}          <- XTTS params voice 2 (v21)
  [2, EN, 0.85, +8, -5, +1, -1, 90, 9000, 0.5, 0.5, 0.2]        <- audio params voice 2

  rep_pen  guidelines:
    4.0  -> expressive voice, natural variation
    5.0  -> standard (default)
    6.0-7.0 -> monotone voice, prevent robotic repetitions

  len_pen  guidelines:
    0.9  -> dense/fast speaker  (push model toward longer output)
    1.0  -> neutral (default)
    1.1  -> breathy/slow speaker

  ==============================================================================================
  To get good values for each voice you can use in the same folder : voice_analyser.py
  ==============================================================================================

Pause syntax:
  [pause=2s]           -> 2 second silence
  [pause=4s,start]     -> silence adjusted so total (speech + pause) = 4s

 ====================================================================
 To get from an mp3 song directly the txt and the according pauses :
 you can use in the same folder : transcribe_to_txt.py
 ====================================================================

Punctual music syntax (declare volume/duration at top, trigger inline):
  music_1=192s,-15   -> file #1: 192s duration, -15 dB attenuation
  music_2=-10        -> file #2: full duration, -10 dB
  [music=1]          -> trigger music #1 at this position

Ambient music:
  ambient_vol=-12  -> loops throughout the whole track at -12 dB
  (ambient file auto-detected: full path must contain "ambient" -- e.g. ~/XTTS/Ambient_Musics/forest.wav)
"""

from TTS.api import TTS
from pydub import AudioSegment
from pydub.effects import normalize, compress_dynamic_range
import subprocess
import re
import sys
import os
import time
from datetime import timedelta
import tempfile
import random
import math
import numpy as np
import torch

# v24: low-level XTTS path (honours all cloning knobs + caches latents per voice).
# xtts_clone.py and xtts_settings.py are required beside this script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtts_clone as _XC
import take_guard as _TG

# Extra seeds tried when a take looks broken (--take-guard N, 0 = off).
TAKE_GUARD_RETRIES = 3
# --match-prosody: strength of the pitch/range correction (0 = off, 1 = full).
MATCH_PROSODY = 0.0
from xtts_settings import generator_params, ALIASES, LONG_NAMES, validate
_LAT_CACHE = {}

# ─────────────────────────────────────────────────────────────────────────────
# Default audio config (optimised for voice cloning, anti-artifact)
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_AUDIO_CONFIG = {
    'speed': 0.90,          # playback speed (rubberband)
    'volume': +3,           # voice volume boost in dB (files are often quiet)
    'eq_low': -2,           # 80-300 Hz  (reduce rumble)
    'eq_mid': +3,           # 300-3000 Hz (boost presence)
    'eq_high': -4,          # 3000-8000 Hz (cut artifacts, keep clarity)
    'highpass': 90,         # first-order: -3 dB at 90 Hz, 6 dB/octave below
    'lowpass': 8000,        # first-order: on a 24 kHz render a treble tilt, -2.3 dB
                            # at 4 kHz and -4.9 dB at 8 kHz, not a cut; 0 = off
    'noise_reduction': 0.5, # noise reduction strength (0=off, 2=aggressive)
    'compression': 0.4,     # dynamic compression (0=off, 2=heavy)
    'deesser': 0.3,         # de-esser strength (0=off, 1=max)
    'reverb': 0.0,          # reverb wet level 0=off 1=max (ffmpeg aecho)
    'noise_gate': 0,        # noise gate threshold dB (0=off, e.g. -40)
    'pan': 0.0,             # stereo pan -1.0=left 0=center +1.0=right
    'limiter': 0,           # output limiter 0=off 1=on
    'language': 'fr'        # XTTS language code
}

# Alias for backward compatibility
CONFIG_AUDIO_DEFAUT = DEFAULT_AUDIO_CONFIG

# ─────────────────────────────────────────────────────────────────────────────
# Default XTTS params
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_XTTS_PARAMS = {
    'seed': None,
    'trim_start': 100,          # trim start ms  (XTTS artifact at beginning)
    'trim_end': 500,            # trim end ms    (XTTS tail artifact)
    'fade_in': 150,             # fade-in ms
    'fade_out': 300,            # fade-out ms
    'temperature': 0.65,
    'top_k': 50,
    'top_p': 0.85,
    'repetition_penalty': 5.0, # anti-bégaiement / anti-répétition
    'length_penalty': 1.0,     # <1 = plus court, >1 = plus long
    'gpt_cond_len': 30,        # seconds of reference WAV used for cloning (default 30)
    'gpt_cond_chunk_len': 4,   # GPT conditioning chunk size in seconds (default 4)
    'sound_norm_refs': 0,      # normalise reference WAV before cloning (0=off, 1=on)
    'num_beams': 1,
    'do_sample': 1,
    'max_ref_len': 30,
}

# Seconds of reference used for the SPEAKER EMBEDDING via the low-level path.
# tts_to_file silently caps this at 10 s (XttsConfig default) — a major cause of
# weak cloning. The low-level path honours it.
MAX_REF_LEN = 30  # legacy constant; per-voice max_ref_len now takes precedence

# Alias used internally
PARAMS_GLOBAUX_DEFAUT = DEFAULT_XTTS_PARAMS


# ─────────────────────────────────────────────────────────────────────────────
# Text cleaning
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text):
    from text_alignment import spoken_text
    return spoken_text(text)


# ─────────────────────────────────────────────────────────────────────────────
# Audio processing helpers
# ─────────────────────────────────────────────────────────────────────────────

def apply_eq(audio_segment, graves_db=0, mediums_db=0, aigus_db=0, headroom_db=0.0):
    """
    Apply a 3-band equaliser via FFmpeg.
      lows   : 80-300 Hz
      mids   : 300-3000 Hz
      highs  : 3000-8000 Hz

    headroom_db lowers the audio by that much BEFORE the bands, in the same
    filter graph, so that a boost has room below full scale; the caller gives
    it back at the volume step (see render_voice_chain).
    """
    if graves_db == 0 and mediums_db == 0 and aigus_db == 0:
        return audio_segment

    temp_in  = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_out = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)

    try:
        audio_segment.export(temp_in.name, format='wav')

        filters = []
        headroom_db = max(0.0, float(headroom_db or 0))
        if headroom_db > 0:
            filters.append(f"volume=-{headroom_db:.6g}dB")
            print(f"      [*]  EQ headroom: -{headroom_db:.1f} dB before the boost, "
                  f"given back at the volume step")
        if graves_db  != 0: filters.append(f"equalizer=f=120:t=h:width=160:g={graves_db}")
        if mediums_db != 0: filters.append(f"equalizer=f=1500:t=h:width=2000:g={mediums_db}")
        if aigus_db   != 0: filters.append(f"equalizer=f=5000:t=h:width=3000:g={aigus_db}")
        boost = max(graves_db, mediums_db, aigus_db) > 0
        if boost:
            # A boost can push the peaks past full scale, and this stage writes
            # 16-bit audio: measured on a voice peaking at -1 dBFS, +4 dB was
            # enough to clip 1-2 % of the samples, before the volume and the
            # final limiter could do anything. Overs are limited here instead;
            # below full scale the limiter does nothing. With headroom_db the
            # boost stays under full scale and this is only a safety net.
            filters.append(_limiter_filter())

        subprocess.run(
            ['ffmpeg', '-i', temp_in.name, '-af', ','.join(filters),
             '-c:a', _PCM_CODECS.get(audio_segment.sample_width, 'pcm_s16le'),
             '-y', temp_out.name],
            check=True, capture_output=True
        )
        out = AudioSegment.from_wav(temp_out.name)
        if boost and out.max_dBFS > LIMIT_DBFS - 0.1:
            print("      [*]  EQ boost reached full scale: peaks limited (they used to clip)")
        return out
    except FileNotFoundError:
        print("  [!]  ffmpeg not found in PATH -- effect skipped, "
              "audio kept unprocessed (install ffmpeg or restart the app "
              "after adding it to PATH)")
        return audio_segment
    except subprocess.CalledProcessError as e:
        print(f"  [!]  EQ error: {e}")
        return audio_segment
    finally:
        for f in (temp_in.name, temp_out.name):
            if os.path.exists(f):
                try:
                    os.unlink(f)
                except OSError:
                    pass    # Windows keeps the file locked while it is open


def _trailing_silence_ms(seg, floor_db=-45.0, max_ms=1200):
    """Milliseconds of near-silence at the end of a segment.

    Used to bound trim_end so it can never cut into speech. The threshold is
    relative to the segment's own peak, so it works on quiet and loud renders
    alike.
    """
    try:
        step = 10
        limit = min(int(max_ms), max(0, len(seg) - 10))
        thresh = seg.max_dBFS + floor_db
        silent = 0
        while silent < limit:
            chunk = seg[len(seg) - silent - step: len(seg) - silent]
            if len(chunk) == 0 or chunk.dBFS > thresh:
                break
            silent += step
        return int(silent)
    except Exception:
        return int(max_ms)


def apply_filters(audio_segment, highpass_hz=0, lowpass_hz=0):
    """Apply high-pass and low-pass filters (0 = off).

    pydub's first-order RC filters, 6 dB/octave. At the 24 kHz of an XTTS
    render the low-pass is a tilt of the whole upper band, not a cut above
    lowpass_hz: lp 9000 takes 2.1 dB at 4 kHz and 4.5 dB at 8 kHz
    (ltas_match.rc_lowpass_db models both filters exactly).
    """
    if highpass_hz > 0: audio_segment = audio_segment.high_pass_filter(highpass_hz)
    if lowpass_hz  > 0: audio_segment = audio_segment.low_pass_filter(lowpass_hz)
    return audio_segment


def apply_noise_reduction(audio_segment, force=0.8):
    """
    Noise reduction via FFmpeg afftdn filter.
    force: 0.0=off  1.0=normal  2.0=aggressive
    """
    if force <= 0:
        return audio_segment

    temp_in  = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_out = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)

    try:
        audio_segment.export(temp_in.name, format='wav')
        noise_floor = max(-80, min(-20, -60 + (force * 20)))
        subprocess.run(
            ['ffmpeg', '-i', temp_in.name, '-af', f'afftdn=nf={noise_floor}:tn=1', '-y', temp_out.name],
            check=True, capture_output=True
        )
        return AudioSegment.from_wav(temp_out.name)
    except FileNotFoundError:
        print("  [!]  ffmpeg not found in PATH -- effect skipped, "
              "audio kept unprocessed (install ffmpeg or restart the app "
              "after adding it to PATH)")
        return audio_segment
    except subprocess.CalledProcessError as e:
        print(f"  [!]  Noise reduction error: {e}")
        return audio_segment
    finally:
        for f in (temp_in.name, temp_out.name):
            if os.path.exists(f):
                try:
                    os.unlink(f)
                except OSError:
                    pass    # Windows keeps the file locked while it is open

def apply_compression(audio_segment, ratio=0.5):
    """
    Dynamic range compression.
    ratio: 0=off  0.5=light  1.0=medium  2.0=heavy
    """
    if ratio <= 0:
        return audio_segment
    threshold_db = -20 - (ratio * 10)
    return compress_dynamic_range(
        audio_segment,
        threshold=threshold_db,
        ratio=4.0, attack=5.0, release=50.0
    )


def apply_deesser(audio_segment, force=0.3):
    """
    De-esser: attenuate sibilance (5-8 kHz) via FFmpeg.
    force: 0=off  1=max
    """
    if force <= 0:
        return audio_segment

    temp_in  = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_out = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)

    try:
        audio_segment.export(temp_in.name, format='wav')
        intensity = min(1.0, force)
        subprocess.run(
            ['ffmpeg', '-i', temp_in.name,
             '-af', f'equalizer=f=6500:t=h:width=2000:g=-{intensity*10}',
             '-y', temp_out.name],
            check=True, capture_output=True
        )
        return AudioSegment.from_wav(temp_out.name)
    except FileNotFoundError:
        print("  [!]  ffmpeg not found in PATH -- effect skipped, "
              "audio kept unprocessed (install ffmpeg or restart the app "
              "after adding it to PATH)")
        return audio_segment
    except subprocess.CalledProcessError as e:
        print(f"  [!]  De-esser error: {e}")
        return audio_segment
    finally:
        for f in (temp_in.name, temp_out.name):
            if os.path.exists(f):
                try:
                    os.unlink(f)
                except OSError:
                    pass    # Windows keeps the file locked while it is open



def apply_reverb(audio_segment, wet=0.3):
    """
    Room reverb via FFmpeg aecho filter.
    wet: 0=off  0.3=subtle  0.7=prominent  1.0=max
    Creates a natural room feel — useful for meditation voice presence.
    """
    if wet <= 0:
        return audio_segment

    temp_in  = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_out = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)

    try:
        audio_segment.export(temp_in.name, format='wav')
        w     = min(1.0, wet)
        # Multi-tap echo: three reflections at 25ms / 50ms / 80ms
        # Decay scaled by wet level; out_gain reduced to avoid clipping.
        # aecho refuses a decay of 0 ("out of allowed range: (0, 1]"): rounded
        # to two decimals, any wet below 0.028 gave one, and the voice came out
        # dry with a "Reverb error". The floor, 0.01, is an echo 40 dB down;
        # from 0.028 on, the filter is the one rendered before.
        d1    = max(0.01, round(w * 0.45, 2))
        d2    = max(0.01, round(w * 0.30, 2))
        d3    = max(0.01, round(w * 0.18, 2))
        out_g = round(max(0.5, 0.95 - w * 0.15), 2)
        flt   = f"aecho=0.8:{out_g}:25|50|80:{d1}|{d2}|{d3}"
        subprocess.run(
            ['ffmpeg', '-i', temp_in.name, '-af', flt, '-y', temp_out.name],
            check=True, capture_output=True
        )
        return AudioSegment.from_wav(temp_out.name)
    except FileNotFoundError:
        print("  [!]  ffmpeg not found in PATH -- effect skipped, "
              "audio kept unprocessed (install ffmpeg or restart the app "
              "after adding it to PATH)")
        return audio_segment
    except subprocess.CalledProcessError as e:
        print(f"  [!]  Reverb error: {e}")
        return audio_segment
    finally:
        for f in (temp_in.name, temp_out.name):
            if os.path.exists(f):
                try:
                    os.unlink(f)
                except OSError:
                    pass    # Windows keeps the file locked while it is open


def apply_noise_gate(audio_segment, threshold_db=-40):
    """
    Noise gate via FFmpeg agate filter.
    threshold_db: 0=off  -40=gentle  -30=moderate  -20=aggressive
    Attenuates signal that falls below threshold — cleans breath noise and
    background hiss between words.
    """
    if threshold_db >= 0:
        return audio_segment

    temp_in  = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_out = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)

    try:
        audio_segment.export(temp_in.name, format='wav')
        # agate threshold is a linear ratio (0-1)
        thr_linear = round(10 ** (threshold_db / 20), 6)
        flt = f"agate=threshold={thr_linear}:ratio=10:attack=10:release=200:makeup=1"
        subprocess.run(
            ['ffmpeg', '-i', temp_in.name, '-af', flt, '-y', temp_out.name],
            check=True, capture_output=True
        )
        return AudioSegment.from_wav(temp_out.name)
    except FileNotFoundError:
        print("  [!]  ffmpeg not found in PATH -- effect skipped, "
              "audio kept unprocessed (install ffmpeg or restart the app "
              "after adding it to PATH)")
        return audio_segment
    except subprocess.CalledProcessError as e:
        print(f"  [!]  Noise gate error: {e}")
        return audio_segment
    finally:
        for f in (temp_in.name, temp_out.name):
            if os.path.exists(f):
                try:
                    os.unlink(f)
                except OSError:
                    pass    # Windows keeps the file locked while it is open


def apply_pan(audio_segment, pan_value=0.0):
    """
    Stereo panning via pydub.
    pan_value: -1.0=hard left  0.0=center  +1.0=hard right
    Converts mono to stereo if needed. Useful with parallel overlay blocks.
    """
    if pan_value == 0.0:
        return audio_segment
    pan_value = max(-1.0, min(1.0, pan_value))
    # Ensure stereo
    if audio_segment.channels == 1:
        audio_segment = audio_segment.set_channels(2)
    return audio_segment.pan(pan_value)


LIMITER_FILTER = "alimiter=level_in=1:level_out=1:limit=0.99:attack=5:release=50:level=disabled"
LIMIT_DBFS = 20.0 * math.log10(0.99)          # -0.087 dBFS
# Keep the bit depth of the segment: without an explicit codec, FFmpeg writes
# 16-bit WAV whatever the input was.
_PCM_CODECS = {1: 'pcm_u8', 2: 'pcm_s16le', 3: 'pcm_s24le', 4: 'pcm_s32le'}
_LIMITER_LATENCY = None


def _limiter_filter():
    """LIMITER_FILTER, delay-compensated when this FFmpeg supports it.

    alimiter looks 5 ms ahead. Without latency=1 it delays the audio by those
    5 ms and drops the last 5 ms of every sentence (measured with FFmpeg 6.1).
    The option does not exist in older FFmpeg builds, so it is probed once.
    """
    global _LIMITER_LATENCY
    if _LIMITER_LATENCY is None:
        try:
            info = subprocess.run(['ffmpeg', '-hide_banner', '-h', 'filter=alimiter'],
                                  capture_output=True, text=True, timeout=30)
            _LIMITER_LATENCY = 'latency' in (info.stdout + info.stderr)
        except (OSError, subprocess.SubprocessError):
            _LIMITER_LATENCY = False
    return LIMITER_FILTER + (':latency=1' if _LIMITER_LATENCY else '')


def _pydub_gain(audio_segment, gain_db, reason=None):
    """Plain pydub gain, with a warning when it is going to clip.

    pydub applies the gain to the integer samples and saturates them: any
    peak pushed above full scale is flattened, which is audible distortion.
    """
    if not gain_db:
        return audio_segment
    peak = audio_segment.max_dBFS
    if math.isfinite(peak) and peak + gain_db > 0.0:
        print(f"  [!]  Volume {gain_db:+.1f} dB on peaks at {peak:.1f} dBFS"
              f"{' (' + reason + ')' if reason else ''}: they reach "
              f"{peak + gain_db:+.1f} dBFS and are CLIPPED. Lower the volume "
              f"or turn the limiter on.")
    return audio_segment + gain_db


def apply_gain_and_limit(audio_segment, gain_db=0.0, limiter=True):
    """Volume, then the output limiter, in ONE floating-point FFmpeg pass.

    The limiter used to run before the volume step: a positive volume was
    added after the protection, and pydub saturates integer samples, so a
    sentence peaking at -1 dBFS with +6 dB came out with most of its peaks
    flattened. Here FFmpeg's volume filter works in floating point and the
    limiter follows it in the same filter graph, so nothing is quantised or
    clipped between the two. Limit at 0.99 (-0.09 dBFS), as before.

    limiter=False applies the gain alone (plain pydub), warning if it clips.
    If FFmpeg is missing or fails, the gain is still applied -- dropping it
    would change the level -- and the missing limiter is reported.
    """
    gain_db = float(gain_db)
    if not math.isfinite(gain_db):
        raise ValueError("volume must be a finite number of dB")
    if not limiter:
        return _pydub_gain(audio_segment, gain_db, "limiter off")

    # The gain is linear, so the peak entering the limiter is known exactly.
    over = audio_segment.max_dBFS + gain_db - LIMIT_DBFS
    if math.isfinite(over) and over > 0.05:
        print(f"      [*]  Limiter: peaks reduced by {over:.1f} dB"
              f"{' -- heavy limiting is audible, lower the volume' if over > 6 else ''}")
    limiter_filter = _limiter_filter()
    flt = limiter_filter if not gain_db else f"volume={gain_db:.6g}dB,{limiter_filter}"
    codec = _PCM_CODECS.get(audio_segment.sample_width, 'pcm_s16le')
    temp_in  = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_out = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_in.close()
    temp_out.close()

    try:
        audio_segment.export(temp_in.name, format='wav')
        subprocess.run(
            ['ffmpeg', '-i', temp_in.name, '-af', flt, '-c:a', codec,
             '-y', temp_out.name],
            check=True, capture_output=True
        )
        return AudioSegment.from_wav(temp_out.name)
    except FileNotFoundError:
        print("  [!]  ffmpeg not found in PATH -- limiter skipped "
              "(install ffmpeg or restart the app after adding it to PATH)")
        return _pydub_gain(audio_segment, gain_db, "limiter unavailable")
    except subprocess.CalledProcessError as e:
        print(f"  [!]  Limiter error: {e}")
        return _pydub_gain(audio_segment, gain_db, "limiter failed")
    finally:
        for f in (temp_in.name, temp_out.name):
            if os.path.exists(f):
                try:
                    os.unlink(f)
                except OSError:
                    pass    # Windows keeps the file locked while it is open


def apply_limiter(audio_segment):
    """Output limiter alone (no gain). Kept for callers of the old API."""
    return apply_gain_and_limit(audio_segment, 0.0, limiter=True)


def process_audio(audio_segment, config, xtts_params, limiter=True, eq_headroom_db=0.0):
    """
    Effects stage (per sentence):
    Trim -> Filters -> EQ -> NR -> De-esser -> Compression -> NoiseGate -> Reverb -> Fades -> Pan [-> Limiter]

    Rendering goes through render_voice_chain(), which calls this with
    limiter=False and runs the limiter last, after speed and volume. The
    default (limiter=True) only keeps the old behaviour for direct callers.
    """
    print(f"      [*]  Audio: EQ({config['eq_low']:+.0f}/{config['eq_mid']:+.0f}/{config['eq_high']:+.0f}dB) "
          f"Filters({config['highpass']}-{config['lowpass']}Hz) "
          f"NR({config['noise_reduction']:.1f}) Comp({config['compression']:.1f}) DS({config['deesser']:.1f})")

    # 1. Trim XTTS artifacts
    trim_start = int(xtts_params['trim_start'])
    trim_end   = int(xtts_params['trim_end'])

    # trim_end used to cut blindly. That was safe while tts_to_file left a
    # generous silent tail; the low-level path leaves much less, so the same
    # block started eating the last syllable. Never cut into speech.
    if trim_end > 0:
        _tail_ms = _trailing_silence_ms(audio_segment)
        if _tail_ms < trim_end:
            print(f"      [*]  trim_end {trim_end}ms reduced to {_tail_ms}ms "
                  f"(only {_tail_ms}ms of trailing silence — cutting more "
                  f"would clip the last word)")
            trim_end = _tail_ms

    if trim_start == 0 and trim_end == 0:
        print(f"      [*]  No trim (trim_start=0, trim_end=0)")
    elif trim_start > 0 and trim_end > 0:
        if len(audio_segment) > (trim_start + trim_end + 50):
            audio_segment = audio_segment[trim_start:-trim_end]
            print(f"      [*]  Trimmed: {trim_start}ms start + {trim_end}ms end")
        else:
            print(f"      [*]  Segment too short to trim ({len(audio_segment)}ms), skipped")
    elif trim_start > 0:
        if len(audio_segment) > trim_start + 50:
            audio_segment = audio_segment[trim_start:]
            print(f"      [*]  Trimmed: {trim_start}ms start only")
    elif trim_end > 0:
        if len(audio_segment) > trim_end:
            audio_segment = audio_segment[:-trim_end]
            print(f"      [*]  Trimmed: {trim_end}ms end only")

    # 2. High-pass / low-pass filters
    audio_segment = apply_filters(audio_segment,
                                      highpass_hz=config['highpass'],
                                      lowpass_hz=config['lowpass'])

    # 3. 3-band EQ
    audio_segment = apply_eq(audio_segment,
                                  graves_db=config['eq_low'],
                                  mediums_db=config['eq_mid'],
                                  aigus_db=config['eq_high'],
                                  **({'headroom_db': eq_headroom_db} if eq_headroom_db else {}))

    # 4. Noise reduction
    audio_segment = apply_noise_reduction(audio_segment, force=config['noise_reduction'])

    # 5. De-esser
    audio_segment = apply_deesser(audio_segment, force=config['deesser'])

    # 6. Dynamic compression
    audio_segment = apply_compression(audio_segment, ratio=config['compression'])

    # 7b. Noise gate (clean silence between words)
    ng = config.get('noise_gate', 0)
    if ng < 0:
        audio_segment = apply_noise_gate(audio_segment, threshold_db=ng)
        print(f"      [*]  Noise gate: {ng} dB")

    # 7c. Reverb
    rv = config.get('reverb', 0.0)
    if rv > 0:
        audio_segment = apply_reverb(audio_segment, wet=rv)
        print(f"      [*]  Reverb: wet={rv}")

    # 7. Fades (anti-click between sentences)
    fade_in  = int(xtts_params['fade_in'])
    fade_out = int(xtts_params['fade_out'])
    dur_ms   = len(audio_segment)

    if fade_in > 0 or fade_out > 0:
        # Safety: fades cannot exceed 1/3 of segment length each
        fi_safe = min(fade_in,  dur_ms // 3)
        fo_safe = min(fade_out, dur_ms // 3)
        if fi_safe > 0: audio_segment = audio_segment.fade_in(fi_safe)
        if fo_safe > 0: audio_segment = audio_segment.fade_out(fo_safe)
        note = f"  (reduced, segment={dur_ms}ms)" if (fi_safe != fade_in or fo_safe != fade_out) else ""
        print(f"      [*]  Fades: in={fi_safe}ms  out={fo_safe}ms{note}")
    else:
        print(f"      [*]  Fades: disabled (0/0)")

    # 8b. Pan (stereo positioning)
    pv = config.get('pan', 0.0)
    if pv != 0.0:
        audio_segment = apply_pan(audio_segment, pan_value=pv)
        print(f"      [*]  Pan: {pv:+.2f}")

    # 8c. Limiter (only when called directly; render_voice_chain runs it last)
    if limiter and config.get('limiter', 0):
        audio_segment = apply_limiter(audio_segment)
        print(f"      [*]  Limiter: on")

    return audio_segment


def render_voice_chain(audio_segment, config, xtts_params):
    """The complete per-sentence chain, in its only valid order:

        effects (process_audio) -> speed (rubberband) -> volume -> limiter

    The limiter must be LAST: before, it ran inside process_audio, so both the
    rubberband stretch (which can overshoot the peaks) and the volume step came
    after it, unprotected. The comparator, the validator and test_truncation
    call this same function, so the chain they measure cannot drift from the
    one the generator renders.

    A boosting EQ writes 16-bit audio, so its overs were limited at full
    scale -- BEFORE the volume step. Measured on a real fit (eq_mid +3.3,
    eq_high +4, volume -2): the loudest peaks were clamped at -0.1 dBFS and
    came out at -2.1 dBFS, up to 2 dB of peaks taken for nothing. So the EQ
    now takes its boost off first and the volume step gives it back, in
    floating point, right before the one limiter that matters. Only when
    nothing after the EQ depends on the absolute level: noise reduction,
    compression and the gate do (their thresholds are in dBFS), the de-esser,
    reverb, fades and pan do not. With any of the three on, or the limiter
    off, nothing changes.
    """
    limit = bool(config.get('limiter', 0))
    headroom = 0.0
    if limit and not (float(config.get('noise_reduction', 0) or 0) > 0
                      or float(config.get('compression', 0) or 0) > 0
                      or float(config.get('noise_gate', 0) or 0) < 0):
        headroom = sum(max(0.0, float(config.get(k, 0) or 0))
                       for k in ('eq_low', 'eq_mid', 'eq_high'))
    extra = {'eq_headroom_db': headroom} if headroom > 0 else {}
    audio_segment = process_audio(audio_segment, config, xtts_params, limiter=False, **extra)
    audio_segment = apply_speed_rubberband(audio_segment, config['speed'])
    gain = config.get('volume', 0)
    if headroom > 0:
        gain = float(gain or 0) + headroom
    audio_segment = apply_gain_and_limit(audio_segment, gain, limiter=limit)
    if limit:
        print(f"      [*]  Volume {float(config.get('volume', 0)):+.1f} dB, limiter: on")
    return audio_segment


def apply_speed_rubberband(audio_segment, speed,
                           temp_input=None, temp_output=None):
    """Pitch-preserving speed change; unique scratch files and explicit errors."""
    import math
    import tempfile
    if not math.isfinite(float(speed)) or float(speed) <= 0:
        raise ValueError("speed must be finite and positive")
    if float(speed) == 1.0:
        return audio_segment
    with tempfile.TemporaryDirectory(prefix='xtts_speed_') as work:
        source = temp_input or os.path.join(work, 'in.wav')
        target = temp_output or os.path.join(work, 'out.wav')
        if os.path.realpath(source) == os.path.realpath(target):
            raise ValueError("Speed input/output paths must differ")
        try:
            audio_segment.export(source, format='wav')
            subprocess.run(['rubberband', '-t', str(1.0 / float(speed)), '-c', '1', source, target],
                           check=True, capture_output=True)
            return AudioSegment.from_wav(target)
        finally:
            for path in (source, target):
                if os.path.exists(path):
                    os.remove(path)


# ─────────────────────────────────────────────────────────────────────────────
# Bracket parsers
# ─────────────────────────────────────────────────────────────────────────────

# Per-voice config memory — stores last fully-specified config for each voice number
# so that subsequent short blocks [N, FR, speed, vol] inherit the rest
_voice_last_config = {}


def parse_voice_config(config_str, use_last=True):
    """
    Parse audio bracket:
      [N, speed, vol, eq_low, eq_mid, eq_high, hp, lp, NR, comp, de-ess]
      [N, LANG, speed, vol, eq_low, eq_mid, eq_high, hp, lp, NR, comp, de-ess]

    LANG (FR, EN, ES, ...) is auto-detected in position 2 if non-numeric.
    Returns: (voice_num, config_dict)
    """
    VALID_LANGUAGES = {'fr','en','es','de','it','pt','pl','tr','ru',
                       'nl','cs','ar','zh-cn','hu','ko','ja','hi'}

    config_str = config_str.strip('[]').strip()
    parts = [p.strip() for p in config_str.split(',')]

    try:
        voice_num = int(parts[0])
    except (ValueError, IndexError):
        return None, None

    # Start from last known config for this voice (if any), else use defaults
    # This allows short blocks like [1, FR, 0.9, 7] to inherit previous full config
    # Note: voice_num not yet parsed here, so we do a quick peek
    try:
        _peek_num = int(parts[0])
        if use_last and _peek_num in _voice_last_config:
            config = _voice_last_config[_peek_num].copy()
        else:
            config = DEFAULT_AUDIO_CONFIG.copy()
    except (ValueError, IndexError):
        config = DEFAULT_AUDIO_CONFIG.copy()

    # A float parser handles .9 and 9e-1 consistently with the scoring tools.
    offset = 1
    if len(parts) > 1 and parts[1]:
        try:
            float(parts[1])
        except ValueError:
            lang = parts[1].lower()
            if lang not in VALID_LANGUAGES:
                raise ValueError(f"Unsupported language in audio block: {parts[1]!r}")
            config['language'] = lang
            offset = 2

    param_names = ['speed', 'volume', 'eq_low', 'eq_mid', 'eq_high',
                   'highpass', 'lowpass', 'noise_reduction', 'compression', 'deesser',
                   'reverb', 'noise_gate', 'pan', 'limiter']

    if len(parts) > offset + len(param_names):
        raise ValueError("Too many audio parameters")
    for i, param in enumerate(param_names):
        idx = i + offset
        if idx < len(parts) and parts[idx]:
            try:
                config[param] = float(parts[idx])
            except ValueError as exc:
                raise ValueError(f"Invalid audio value for {param}: {parts[idx]!r}") from exc
    import math
    for key in param_names:
        if not math.isfinite(float(config[key])):
            raise ValueError(f"{key} must be finite")
    if config['speed'] <= 0 or not -1 <= config.get('pan', 0) <= 1:
        raise ValueError("Audio speed must be positive and pan in [-1, 1]")
    if config.get('limiter', 0) not in (0, 1):
        raise ValueError("limiter must be 0 or 1")
    if voice_num < 1:
        raise ValueError("Voice number must be positive")

    print(f"  [OK] Voice {voice_num} [{config['language'].upper()}] "
          f"speed={config['speed']} vol={config['volume']:+.0f}dB")

    # Save as last known config for this voice
    _voice_last_config[voice_num] = config.copy()

    return voice_num, config


def is_params_xtts_bracket(segment):
    """
    Returns True if segment is an XTTS-PARAMS block: {N, seed, ...}
    Curly braces are unambiguous vs audio brackets [ ].
    """
    s = segment.strip()
    return s.startswith('{') and s.endswith('}')


def xtts_block_voice(segment):
    """Voice number of a {N, ...} block: its first field."""
    return int(segment.strip()[1:-1].split(',')[0])


def parse_xtts_params(segment, base_params):
    """Read historical and extended blocks. Seed 0, booleans and top_k=0 are literal."""
    voice_num = int(segment.strip()[1:-1].split(',')[0])
    return voice_num, generator_params(segment, base_params)


def xtts_block_params(segment, params_by_voice, default):
    """(voice, params) of a {N, ...} block. The fields it leaves out come from
    voice N's own last settings, as the README says of short blocks -- not
    from the voice in use: a short {2, 17} met while voice 1 was speaking
    gave voice 2 the settings of voice 1 with seed 17."""
    voice = xtts_block_voice(segment)
    return parse_xtts_params(
        segment, params_by_voice.get(voice, params_by_voice.get(0, default)))


# ─────────────────────────────────────────────────────────────────────────────
# XTTS params extraction (multi-line block syntax)
# ─────────────────────────────────────────────────────────────────────────────

def extract_per_voice_params(text):
    """
    Extract per-voice XTTS params from multi-line block syntax (v19 style).

    Strategy: scan line by line.
    Param lines (seed=, trim_start=, ...) preceding a [N,...] are assigned to voice N.
    Params before the first [N,...] are treated as globals (voice 0 = fallback).

    Returns: dict { 0: {global params},
                    1: {voice 1 params},
                    2: {voice 2 params}, ... }
    Missing values are filled with DEFAULT_XTTS_PARAMS.
    """
    import re as _re

    XTTS_KEYS = {'seed', 'trim_start', 'trim_end', 'fade_in',
                 'fade_out', 'temperature', 'top_k', 'top_p',
                 'repetition_penalty', 'length_penalty',      # v21
                 'gpt_cond_len', 'gpt_cond_chunk_len',        # v23
                 'sound_norm_refs', 'num_beams', 'do_sample', 'max_ref_len'}                            # v23

    RE_PARAM = _re.compile(
        r'^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([-+]?[0-9.]+(?:s)?(?:,[-+]?[0-9.]+)?)\s*$'
    )
    RE_VOICE = _re.compile(r'^\s*\[(\d+)(?:\s*,.*?)?\]\s*$')

    xtts_params_by_voice = {}
    pending = {}

    for line in text.split('\n'):
        if '#' in line:
            line = line.split('#')[0]
        line = line.strip()
        if not line:
            continue

        m_voice = RE_VOICE.match(line)
        if m_voice:
            num = int(m_voice.group(1))
            if pending:
                xtts_params_by_voice[num] = pending.copy()
                pending = {}
            continue

        if '=' in line and not line.startswith('['):
            m = RE_PARAM.match(line)
            if m:
                key, val_str = m.group(1), m.group(2)
                if key in XTTS_KEYS:
                    pending[key] = val_str

    if pending:
        xtts_params_by_voice[0] = pending

    result = {}
    base = DEFAULT_XTTS_PARAMS.copy()
    if 0 in xtts_params_by_voice:
        base = _apply_raw_params(base, xtts_params_by_voice[0])
    result[0] = base.copy()

    for num, raw in xtts_params_by_voice.items():
        if num == 0:
            continue
        p = base.copy()
        result[num] = _apply_raw_params(p, raw)

    return result


def _apply_raw_params(params, raw):
    merged = {ALIASES.get(k, k): v for k, v in params.items()}
    merged.update({ALIASES.get(k, k): v for k, v in raw.items()})
    checked = validate(merged)
    out = params.copy()
    out.update({LONG_NAMES.get(k, k): v for k, v in checked.items()})
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Configuration extraction (music, ambient)
# ─────────────────────────────────────────────────────────────────────────────

def extract_config(text):
    """
    Extract ambient_vol, music configs, and clean text.
    XTTS per-voice params are handled by extract_per_voice_params().
    """
    music_configs = {}
    ambient_vol = None

    # Strip comments
    clean_lines = []
    for line in text.split('\n'):
        if '#' in line:
            line = line.split('#')[0]
        line = line.rstrip()
        if line:
            clean_lines.append(line)

    text_out = []
    for line in clean_lines:
        stripped = line.strip()

        if '=' in stripped and not stripped.startswith('['):
            match = re.match(
                r'^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([-+]?[0-9.]+(?:s)?(?:,[-+]?[0-9.]+)?)\s*$',
                stripped
            )
            if match:
                name     = match.group(1)
                val_str  = match.group(2)

                if name == 'ambient_volume':
                    ambient_vol = float(val_str)
                    print(f"   [*] Ambient volume: {ambient_vol} dB")

                elif name.startswith('music_'):
                    try:
                        idx = int(name.replace('music_', ''))
                        if ',' in val_str:
                            parts   = val_str.split(',')
                            dur_str = parts[0].strip()
                            vol     = float(parts[1].strip())
                            dur_sec = float(dur_str[:-1]) if dur_str.endswith('s') else float(dur_str)
                            music_configs[idx] = (dur_sec, vol)
                            print(f"   [*] Music #{idx}: duration {dur_sec}s, volume {vol} dB")
                        else:
                            vol = float(val_str)
                            music_configs[idx] = (None, vol)
                            print(f"   [*] Music #{idx}: full duration, volume {vol} dB")
                    except ValueError:
                        print(f"   [!]  Invalid music config: {name}={val_str}")

                continue

        text_out.append(line)

    return ambient_vol, music_configs, '\n'.join(text_out)


# ─────────────────────────────────────────────────────────────────────────────
# Audio file parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_audio_files(args):
    """
    Classify audio files. Voice files are grouped by "--" separators:
      - Path contains "voices_cloning"  -> voice file (grouped by --)
      - Path contains "ambient"         -> ambient track
      - Anything else                   -> punctual music file
      - "--"                            -> separator between voice groups

    voice_files is a list of lists: [[ref1, ref2], [ref3], ...]
    Each inner list = one XTTS voice with potentially multiple references.

    Returns: (voice_files, ambient_file, punctual_music_files)
    """
    if any(arg in ('--voice', '--ambient', '--sound') for arg in args):
        import argparse
        parser = argparse.ArgumentParser(description="Assign audio files to Studio roles")
        parser.add_argument('--voice', nargs='+', action='append', required=True,
                            metavar='ARG', help='voice number followed by its reference files')
        parser.add_argument('--ambient', metavar='FILE')
        parser.add_argument('--sound', action='append', default=[], metavar='FILE')
        media = parser.parse_args(args)
        slots = {}
        for number, *paths in media.voice:
            if not number.isascii() or not number.isdecimal() or int(number) < 1 or not paths:
                parser.error('--voice requires a positive voice number and at least one reference')
            slot = int(number)
            if slot in slots:
                parser.error(f'Voice {slot} is listed twice. Group its references after one --voice.')
            slots[slot] = paths
        for path in [ref for refs in slots.values() for ref in refs] + media.sound + (
                [media.ambient] if media.ambient else []):
            if not os.path.isfile(path):
                parser.error(f'Audio file not found: {path}')
        for slot, paths in slots.items():
            for index, path in enumerate(paths, 1):
                print(f'   [*] Voice #{slot} ref #{index}: {os.path.abspath(path)}')
        return [slots.get(i, []) for i in range(1, max(slots) + 1)], media.ambient, media.sound

    voice_groups = [[]]   # legacy positional command: infer roles from paths
    ambient_file = None
    music_files  = []

    for fpath in args:
        if fpath == '--':
            # Start a new voice group
            if voice_groups[-1]:  # only if current group has files
                voice_groups.append([])
            continue

        if not os.path.exists(fpath):
            print(f"[!]  File not found: {fpath}")
            continue

        path_lower = fpath.lower()

        if "ambient" in path_lower:
            ambient_file = fpath
            print(f"   [*] Ambient file: {os.path.basename(fpath)}")
        elif any(x in path_lower for x in ("voices_cloning", "voices_clonin")):
            voice_groups[-1].append(fpath)
            v_idx = len(voice_groups)
            r_idx = len(voice_groups[-1])
            print(f"   [*] Voice #{v_idx} ref #{r_idx}: {os.path.basename(fpath)}")
        else:
            music_files.append(fpath)
            print(f"   [*] Music #{len(music_files)}: {os.path.basename(fpath)}")

    # Filter empty groups and flatten single-ref groups
    voice_files = [g for g in voice_groups if g]

    # If no -- separator was used, treat all voices as separate single-ref voices
    # (backward compatible: each file = one voice)
    if not any(fpath == '--' for fpath in args):
        # Already grouped correctly (one file per group from old behavior)
        pass

    for i, group in enumerate(voice_files):
        if len(group) > 1:
            print(f"   [*] Voice #{i+1}: {len(group)} references (will be averaged)")

    return voice_files, ambient_file, music_files


# ─────────────────────────────────────────────────────────────────────────────
# Sentence audio generator (helper — shared by main loop and parallel blocks)
# ─────────────────────────────────────────────────────────────────────────────

class ScriptError(ValueError):
    """A script that cannot be rendered with the voices given (3.11.1)."""


# [parallel...] and [/parallel] come BEFORE [\d+...] in the alternation, so
# that the generic bracket pattern does not swallow them.
_SEGMENTS = re.compile(
    r'(\{[^}]+\}'
    r'|\[pause=[\d.]+s?(?:,start)?\]'
    r'|\[parallel[^\]]*\]'
    r'|\[/parallel\]'
    r'|\[\d+(?:\s*,\s*[^]]*?)?\]'
    r'|\[music=\d+(?:,(?:music_\d+|[\d.]+s?,)?[-+]?\d+)?\])')


def script_segments(clean_content):
    return [s for s in _SEGMENTS.split(clean_content) if s and s.strip()]


def script_voice_numbers(segments):
    """Voice numbers the script switches to: {N, ...} and [N, ...] blocks.
    0 is not a voice (a block for every voice), so it is left out."""
    numbers = set()
    for segment in segments:
        m = re.match(r'[\[{]\s*(\d+)\s*(?:,|[\]}])', segment.strip())
        if m and int(m.group(1)) > 0:
            numbers.add(int(m.group(1)))
    return numbers


def check_script_voices(segments, voice_files):
    """Stop before the model loads when the script uses a voice without references."""
    missing = sorted(n for n in script_voice_numbers(segments)
                     if n > len(voice_files) or not voice_files[n - 1])
    if missing:
        names = ', '.join(str(n) for n in missing)
        raise ScriptError(
            f"No reference file for voice{'s' if len(missing) > 1 else ''} {names}, used by "
            f"the script. Fill Voice [{missing[0]}] in [Gen], or give --voice {missing[0]} FILE "
            f"on the command line.")


def generate_sentence_audio(clean, voice_num, voice_files, tts_instances,
                             config, xtts_params, temp_file, take_selector=None):
    """
    Generate and fully process audio for a single clean sentence.
    Returns AudioSegment on success, None on error.
    Pipeline: TTS -> render_voice_chain (effects -> rubberband -> volume -> limiter)
    """
    if not 1 <= voice_num <= len(voice_files) or not voice_files[voice_num - 1]:
        raise ScriptError(f'No references assigned to voice {voice_num}')
    if voice_num not in tts_instances:
        print(f"  [!]  TTS instance for voice {voice_num} not found")
        return None

    speaker_wav = voice_files[voice_num - 1]
    # speaker_wav can be a list (multiple references) or a single path
    if isinstance(speaker_wav, list) and len(speaker_wav) == 1:
        speaker_wav = speaker_wav[0]  # unwrap single-item list
    try:
        model = tts_instances[voice_num].synthesizer.tts_model
        refs = speaker_wav if isinstance(speaker_wav, (list, tuple)) else [speaker_wav]
        fingerprints = tuple((os.path.abspath(p), os.stat(p).st_mtime_ns,
                              os.stat(p).st_size) for p in refs)
        lat_key = (id(model), fingerprints,
                   int(xtts_params.get('gpt_cond_len', 30)),
                   int(xtts_params.get('gpt_cond_chunk_len', 4)),
                   int(xtts_params.get('max_ref_len', 30)),
                   bool(xtts_params.get('sound_norm_refs', 0)),
                   int(xtts_params.get('speaker_ref_len', 0)),
                   float(xtts_params.get('ref_trim_db', 0)))
        if lat_key not in _LAT_CACHE:
            _LAT_CACHE[lat_key] = _XC.compute_latents(
                model, speaker_wav, gpt_cond_len=lat_key[2],
                gpt_cond_chunk_len=lat_key[3], max_ref_len=lat_key[4],
                sound_norm_refs=lat_key[5],
                **{k: xtts_params[k] for k in ('speaker_ref_len', 'ref_trim_db')
                   if xtts_params.get(k, 0)})
            print(f"  [*] Voice {voice_num}: conditioning cached "
                  f"(gpt={lat_key[2]}s, chunk={lat_key[3]}s, ref={lat_key[4]}s)")

        def render_once(seed):
            _XC.generate(
                model, clean, config.get('language', 'fr'), _LAT_CACHE[lat_key],
                temp_file, temperature=xtts_params['temperature'],
                length_penalty=xtts_params['length_penalty'],
                repetition_penalty=xtts_params['repetition_penalty'],
                top_k=int(xtts_params['top_k']), top_p=xtts_params['top_p'],
                num_beams=int(xtts_params.get('num_beams', 1)),
                do_sample=bool(xtts_params.get('do_sample', 1)),
                enable_text_splitting=True, speed=1.0,
                seed=seed,
                **({'typical_p': xtts_params['typical_p']} if xtts_params.get('typical_p', 1.) < 1 else {}))
            audio = AudioSegment.from_wav(temp_file)
            return render_voice_chain(audio, config, xtts_params)

        def render(seed):
            # XTTS sometimes babbles: a guttural pitchless breath, or a take far too
            # long for its words. Such takes are rendered again with another seed.
            return _TG.guarded(render_once, clean, float(config.get('speed', 1.0)), seed,
                               retries=TAKE_GUARD_RETRIES)

        seed = xtts_params.get('seed')
        if take_selector and xtts_params.get('do_sample', 1) and xtts_params.get('num_beams', 1) == 1:
            take = take_selector.choose(render, fingerprints, clean, config.get('language', 'fr'), seed)
        else:
            take = render(seed)
        strength = globals().get("MATCH_PROSODY", 0.0)
        if strength and take is not None:
            # Only the selected, isolated voice. Script pauses and sound beds are added later.
            try:
                from prosody_match import match_segment
                return match_segment(take, fingerprints, strength, voice_num)
            except Exception as exc:
                print(f"[!] Could not match prosody; using the original take: {exc}")
        return take
    except FileNotFoundError as e:
        # An external tool is missing (almost always ffmpeg or rubberband).
        # Returning None here drops the sentence, and dropping every sentence
        # produced a silent, zero-length render with no visible cause.
        print(f"  [!]  Missing external tool: {e}")
        print("  [!]  ffmpeg/rubberband not found on PATH. If you just added it, "
              "RESTART the app: a running process keeps its old PATH.")
        return None
    except Exception as e:
        print(f"  [!]  Error generating sentence audio: {type(e).__name__}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Parallel block processor (NEW in v22)
# ─────────────────────────────────────────────────────────────────────────────

def process_parallel_block(inner_segments, voice_files, tts_instances,
                            xtts_params_by_voice, offsets, temp_file, render_sentence=None):
    """
    Process a [parallel] ... [/parallel] block.

    inner_segments : list of segment strings between [parallel] and [/parallel]
    offsets        : list of absolute start times in ms for voices 2, 3, 4, ...
                     Voice 1 always starts at 0ms.
                     If the list is shorter than the number of voices, extra voices start at 0ms.
                     Examples:
                       []          -> all voices at 0ms
                       [1000]      -> voice 2 at 1s, others at 0ms
                       [1000,5000] -> voice 2 at 1s, voice 3 at 5s
    temp_file      : path for TTS temp WAV output

    Returns: (mixed AudioSegment, total_duration_ms, sentences_generated_count)
    """
    render_sentence = render_sentence or generate_sentence_audio
    offsets_str = ','.join(f"{o/1000:.1f}s" for o in offsets) if offsets else "0s"
    print(f"\n  [PARALLEL] Starting parallel block (offsets=[{offsets_str}], "
          f"{len(inner_segments)} inner segments)")

    # ── Parse inner segments into per-voice tracks ────────────────────────────
    # Each track is a list of ('text', clean_text, config, xtts_params)
    #                     or  ('pause', duration_ms)
    tracks = {}          # {voice_num: [items]}
    track_order = []     # keeps insertion order of voice numbers

    # Initial state inherits from the outer context defaults
    cur_voice = 1
    cur_config = DEFAULT_AUDIO_CONFIG.copy()
    cur_xtts   = xtts_params_by_voice.get(1, xtts_params_by_voice.get(0, DEFAULT_XTTS_PARAMS.copy()))
    # The {N, ...} blocks written inside this block, per voice. The documented
    # layout puts {N, ...} BEFORE [N, ...], and the [N, ...] used to reload the
    # settings from outside the block: every {} written here was discarded.
    # They stay local to the block, as before.
    local_xtts = {}

    def ensure_track(vn):
        if vn not in tracks:
            tracks[vn] = []
            track_order.append(vn)

    for seg in inner_segments:
        seg = seg.strip()
        if not seg:
            continue

        # XTTS params block  {N, ...}
        if is_params_xtts_bracket(seg):
            vn, new_params = xtts_block_params(
                seg, {**xtts_params_by_voice, **local_xtts}, DEFAULT_XTTS_PARAMS.copy())
            if vn and (vn > len(voice_files) or not voice_files[vn - 1]):
                raise ScriptError(f'No references assigned to voice {vn}')
            if vn:
                local_xtts[vn] = new_params
                cur_voice = vn
                cur_xtts  = new_params
                print(f"  [PARALLEL] XTTS params -> voice {vn}")

        # Audio bracket  [N, ...]
        elif seg.startswith('[') and not seg.startswith('[pause=') and \
             not seg.startswith('[music=') and \
             ((',' in seg) or (len(seg) > 1 and seg[1].isdigit())):
            vn, cfg = parse_voice_config(seg)
            if vn and (vn > len(voice_files) or not voice_files[vn - 1]):
                raise ScriptError(f'No references assigned to voice {vn}')
            if vn:
                cur_voice  = vn
                cur_config = cfg
                cur_xtts   = local_xtts.get(vn, xtts_params_by_voice.get(
                    vn, xtts_params_by_voice.get(0, DEFAULT_XTTS_PARAMS.copy())))

        # Punctual sound. It cannot be generated here: the main loop schedules
        # music at an ABSOLUTE position and overlays it at the end, and a
        # parallel block does not know where it will sit until it is placed.
        # So record it against the current track and hand the relative offsets
        # back to the caller, which knows the block's start.
        elif seg.startswith('[music='):
            mm = re.search(r'\[music=(\d+)\]', seg)
            if mm:
                ensure_track(cur_voice)
                tracks[cur_voice].append(('music', int(mm.group(1))))
                print(f"  [PARALLEL] Voice {cur_voice}: music #{mm.group(1)} cue")

        # Pause
        elif seg.startswith('[pause='):
            m = re.search(r'\[pause=([\d.]+)s?(?:,start)?\]', seg)
            if m:
                dur_ms = int(float(m.group(1)) * 1000)
                ensure_track(cur_voice)
                tracks[cur_voice].append(('pause', dur_ms))
                print(f"  [PARALLEL] Voice {cur_voice}: pause {float(m.group(1))}s")

        # Text sentence
        elif not seg.startswith('[') and not seg.startswith('{'):
            clean = clean_text(seg)
            if clean:
                ensure_track(cur_voice)
                tracks[cur_voice].append(('text', clean, cur_config.copy(), cur_xtts.copy()))
                print(f"  [PARALLEL] Voice {cur_voice}: \"{clean[:50]}{'...' if len(clean)>50 else ''}\"")

    if not tracks:
        print(f"  [PARALLEL] Empty block — skipped")
        return AudioSegment.empty(), 0, 0, []

    # ── Generate audio for each voice track ──────────────────────────────────
    track_audios = {}   # {voice_num: AudioSegment}
    track_cues   = {}   # {voice_num: [(offset_in_track_ms, music_idx), ...]}
    sentences_count = 0

    for vn in track_order:
        items = tracks[vn]
        track_audio = AudioSegment.empty()
        print(f"\n  [PARALLEL] Generating track for voice {vn} ({len(items)} items)...")

        for item in items:
            if item[0] == 'music':
                # Position within THIS track; turned into an absolute one below.
                track_cues.setdefault(vn, []).append((len(track_audio), item[1]))
                print(f"      [*] Voice {vn}: music #{item[1]} at "
                      f"{len(track_audio)/1000:.1f}s in the block")

            elif item[0] == 'pause':
                dur_ms = item[1]
                track_audio += AudioSegment.silent(duration=dur_ms)
                print(f"      [*] Voice {vn}: silence {dur_ms}ms")

            elif item[0] == 'text':
                _, clean, cfg, xp = item
                print(f"  [*] [Voice {vn}] [parallel] "
                      f"[{cfg['speed']}x, {cfg['volume']:+.0f}dB] "
                      f"{clean[:40]}{'...' if len(clean) > 40 else ''}")

                t_start = time.time()
                audio = render_sentence(clean, vn, voice_files, tts_instances,
                                                cfg, xp, temp_file)
                if audio is not None:
                    track_audio += audio
                    track_audio += AudioSegment.silent(duration=150)
                    t_sent = time.time() - t_start
                    sentences_count += 1
                    print(f"      [*] Duration: {len(audio)/1000:.2f}s  ({t_sent:.1f}s gen)")

        track_audios[vn] = track_audio
        print(f"  [PARALLEL] Track voice {vn}: total {len(track_audio)/1000:.2f}s")

    # ── Mix all tracks with offsets ───────────────────────────────────────────
    voices_ordered = track_order  # preserves declaration order in the block

    # Build per-voice absolute start times:
    # voice index 0 (first declared) always starts at 0ms
    # voice index 1 -> offsets[0] if available, else 0
    # voice index 2 -> offsets[1] if available, else 0
    def get_start_ms(idx):
        if idx == 0:
            return 0
        return offsets[idx - 1] if (idx - 1) < len(offsets) else 0

    # Start with an empty base long enough to hold all tracks
    max_needed = 0
    for idx, vn in enumerate(voices_ordered):
        end_ms = get_start_ms(idx) + len(track_audios[vn])
        if end_ms > max_needed:
            max_needed = end_ms

    mixed = AudioSegment.silent(duration=max_needed)

    for idx, vn in enumerate(voices_ordered):
        start_ms = get_start_ms(idx)
        mixed = mixed.overlay(track_audios[vn], position=start_ms)
        print(f"  [PARALLEL] Mixed voice {vn} at position {start_ms/1000:.2f}s "
              f"(duration {len(track_audios[vn])/1000:.2f}s)")

    # Turn each cue's position inside its track into a position inside the
    # block, by adding that voice's start. The caller adds the block's own
    # start to get an absolute timeline position.
    cues = []
    for idx, vn in enumerate(voices_ordered):
        start_ms = get_start_ms(idx)
        for off_ms, music_idx in track_cues.get(vn, []):
            cues.append((start_ms + off_ms, music_idx))
    cues.sort()
    if cues:
        print("  [PARALLEL] Music cues in this block: "
              + ", ".join(f"#{i} at {t/1000:.1f}s" for t, i in cues))

    print(f"  [PARALLEL] Block complete — total duration {len(mixed)/1000:.2f}s, "
          f"{sentences_count} sentences generated\n")

    return mixed, len(mixed), sentences_count, cues


# ─────────────────────────────────────────────────────────────────────────────
# Parallel block syntax helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_parallel_offset(segment):
    """
    Parse [parallel] or [parallel, offset=1s,5s] -> list of offsets in milliseconds.

    The list contains the absolute start time for voices 2, 3, 4, ...
    Voice 1 always starts at 0ms.

    Examples:
      [parallel]              -> []           voice 1 only, or all at 0
      [parallel, offset=1s]   -> [1000]       voice 2 at 1s
      [parallel, offset=1s,5s]-> [1000, 5000] voice 2 at 1s, voice 3 at 5s

    If there are more voices than offsets, extra voices start at 0ms.
    """
    m = re.search(r'offset\s*=\s*([\d.,s ]+)', segment, re.IGNORECASE)
    if not m:
        return []
    raw = m.group(1)
    # Split on commas, strip trailing 's' and spaces
    parts = [p.strip().rstrip('s').strip() for p in raw.split(',')]
    offsets = []
    for p in parts:
        try:
            offsets.append(int(float(p) * 1000))
        except ValueError:
            pass
    return offsets


def count_total_sentences(segments):
    """
    Count all text sentences across normal segments and parallel block inner segments.
    Used to compute the progress bar total.
    """
    count = 0
    in_parallel = False
    for seg in segments:
        s = seg.strip()
        if not s:
            continue
        if re.match(r'^\[parallel[^\]]*\]$', s, re.IGNORECASE):
            in_parallel = True
            continue
        if re.match(r'^\[/parallel\]$', s, re.IGNORECASE):
            in_parallel = False
            continue
        # Count text lines (not brackets, not curly blocks)
        if not s.startswith('{') and not s.startswith('['):
            count += 1
    return count


# ─────────────────────────────────────────────────────────────────────────────
# Main generation
# ─────────────────────────────────────────────────────────────────────────────

def output_format(path):
    """The container written for this output name, from its extension, or None
    when the extension is not one the generator writes."""
    ext = os.path.splitext(path)[1].lower()
    return {'.wav': 'wav', '.mp3': 'mp3', '.flac': 'flac', '.ogg': 'ogg'}.get(ext)


def resolve_output_path(path):
    """Check the output name BEFORE the synthesis, which can take an hour.

    A name without an extension gets '.wav' -- the file used to be written
    without one, so nothing could open it by its name. An extension the
    generator does not write stops here, with the list of those it does."""
    if not os.path.splitext(path)[1]:
        print(f"[*] Output has no extension: writing {os.path.basename(path)}.wav")
        return path + '.wav'
    if output_format(path) is None:
        raise SystemExit(f"[!] Unsupported output extension "
                         f"{os.path.splitext(path)[1]!r}: use .wav, .mp3, .flac or .ogg")
    return path


def export_final(audio, path, mp3_bitrate=192, mp3_mode='cbr'):
    """Write the final mix in the format its extension names.

    Until 3.10.2 every output was written as WAV whatever its name, so an
    'output.mp3' was a WAV file with an .mp3 name (the size of a WAV) and the
    MP3 bit rate and mode were read from the command line and never used.
    VBR uses LAME's -q scale, mapped as in extract_voices.py and the Video tab."""
    fmt = output_format(path)
    if fmt is None:
        raise ValueError(f"unsupported output extension: {path}")
    if fmt == 'mp3':
        if mp3_mode == 'vbr':
            q = {128: 6, 160: 5, 192: 4, 256: 2, 320: 0}.get(int(mp3_bitrate), 4)
            audio.export(path, format='mp3', codec='libmp3lame', parameters=['-q:a', str(q)])
            return f"MP3 VBR -q:a {q}"
        audio.export(path, format='mp3', codec='libmp3lame', bitrate=f"{int(mp3_bitrate)}k")
        return f"MP3 CBR {int(mp3_bitrate)}k"
    if fmt == 'ogg':
        audio.export(path, format='ogg', codec='libvorbis')
        return "OGG Vorbis"
    audio.export(path, format=fmt)
    return fmt.upper()


def generate_meditation(text, output_file, voice_files, ambient_file, music_files,
                        mp3_bitrate=192, mp3_mode='cbr', voice_takes=1):
    from functools import partial
    render_sentence = generate_sentence_audio
    if voice_takes != 1:
        from voice_takes import VoiceTakeSelector
        render_sentence = partial(render_sentence, take_selector=VoiceTakeSelector(voice_takes))
    with tempfile.TemporaryDirectory(prefix='xtts_studio_render_') as directory:
        return _generate_meditation(text, output_file, voice_files, ambient_file, music_files,
                                    mp3_bitrate, mp3_mode, os.path.join(directory, 'raw.wav'),
                                    render_sentence)


def _generate_meditation(text, output_file, voice_files, ambient_file, music_files,
                         mp3_bitrate, mp3_mode, temp_file, render_sentence):
    # Reset per-voice config memory for this generation run
    _voice_last_config.clear()

    print("[*] Guided Meditation Generator - VERSION 23 - GPT_COND_LEN + REVERB + GATE + PAN + LIMITER")
    print(f"   [*] Available voices: {sum(bool(v) for v in voice_files)}")
    for i, v in enumerate(voice_files, 1):
        if not v:
            continue
        if isinstance(v, list):
            names = " + ".join(os.path.basename(f) for f in v)
            print(f"      Voice {i}: [{names}]")
        else:
            print(f"      Voice {i}: {os.path.basename(v)}")
        from reference_checks import reference_notes
        for note in reference_notes(v):
            print(f"      [!] Voice {i}: {note}")

    # A sharp in {F#4} must be removed before the script comment parser sees it.
    from text_alignment import strip_pitch_marks
    text = strip_pitch_marks(text)
    xtts_params_by_voice = extract_per_voice_params(text)

    # Summary
    for num in sorted(k for k in xtts_params_by_voice if k > 0):
        p = xtts_params_by_voice[num]
        print(f"   [*]  Voice {num}: trim={p['trim_start']:.0f}/{p['trim_end']:.0f}ms "
              f"fade={p['fade_in']:.0f}/{p['fade_out']:.0f}ms "
              f"temp={p['temperature']} top_k={p['top_k']:.0f} top_p={p['top_p']} "
              f"rep_pen={p['repetition_penalty']} len_pen={p['length_penalty']} "
              f"seed={p['seed']}")

    # Initial seed (voice 1 or global fallback)
    params_voice1  = xtts_params_by_voice.get(1, xtts_params_by_voice.get(0, DEFAULT_XTTS_PARAMS))
    sval = params_voice1.get('seed')
    if sval is not None:
        random.seed(sval)
        np.random.seed(sval)
        torch.manual_seed(sval)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sval)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        print(f"[*] Initial seed = {sval} (voice 1)")

    ambient_vol, music_configs, clean_content = extract_config(text)
    # Split text into segments -- v22: also captures [parallel...] and [/parallel].
    # Checked before the model loads: a voice without references used to stop
    # the render only when the script reached it, minutes later (3.11.1).
    segments = script_segments(clean_content)
    check_script_voices(segments, voice_files)

    # Single shared TTS instance — XTTS v2 is a voice cloning model, so
    # the same model handles every voice. The actual voice switch happens
    # later via the speaker_wav argument of tts_to_file(). This saves
    # ~2 GB of VRAM per additional voice (critical on 4 GB GPUs).
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] TTS device: {_device}")
    shared_tts, _ = _XC.load_xtts(_device)
    _LAT_CACHE.clear()
    print('   [*] Low-level cloning active; reference duration and decode mode '
          'come from each voice block. Seed is reapplied per sentence.')
    tts_instances = {i: shared_tts for i, refs in enumerate(voice_files, 1) if refs}
    for i in tts_instances:
        print(f"   [OK] TTS ready for voice {i}")


    voice_audio        = AudioSegment.empty()
    music_to_apply     = []
    position_ms        = 0

    print("\n[*] Generating...\n")

    sentence_count  = 0
    current_voice   = 1
    current_config  = DEFAULT_AUDIO_CONFIG.copy()
    current_xtts_params = xtts_params_by_voice.get(1, xtts_params_by_voice.get(0, DEFAULT_XTTS_PARAMS.copy()))

    # Count all sentences (including inside parallel blocks) for progress bar
    total_sentences = count_total_sentences(segments)

    # Total work units = sentences + post-processing phases
    # (mix music + ambient + save = 3 phases). Used for the GUI progress bar
    # so that 100% only fires when the WAV is actually written to disk.
    POST_PHASES = 3
    total_steps = total_sentences + POST_PHASES
    step_done   = 0

    times_per_sentence = []
    start_time         = time.time()
    last_audio         = None
    last_sentence_pos  = 0

    i = 0
    while i < len(segments):
        segment = segments[i]
        if not segment or not segment.strip():
            i += 1
            continue
        segment = segment.strip()

        # ── [parallel, offset=Xs] block ───────────────────────────────────────
        if re.match(r'^\[parallel[^\]]*\]$', segment, re.IGNORECASE):
            offsets = parse_parallel_offset(segment)
            offsets_str = ','.join(f"{o/1000:.1f}s" for o in offsets) if offsets else "0s"
            print(f"  [*] [parallel] block detected (offsets=[{offsets_str}])")

            # Collect all inner segments until [/parallel]
            inner_segments = []
            j = i + 1
            while j < len(segments):
                s = segments[j].strip()
                if re.match(r'^\[/parallel\]$', s, re.IGNORECASE):
                    break
                inner_segments.append(s)
                j += 1

            # j now points at [/parallel] (or end of list if missing — graceful)
            if j < len(segments):
                i = j + 1  # skip past [/parallel]
            else:
                print(f"  [!]  [parallel] block without [/parallel] — processing to end of script")
                i = j

            # Generate and mix parallel voices
            t_parallel_start = time.time()
            mixed_audio, block_dur_ms, n_sentences, block_cues = process_parallel_block(
                inner_segments, voice_files, tts_instances,
                xtts_params_by_voice, offsets, temp_file, render_sentence
            )

            if block_dur_ms > 0:
                block_start_ms = position_ms
                voice_audio += mixed_audio
                position_ms += block_dur_ms
                # Schedule the block's punctual sounds now that its start on the
                # timeline is known. Before this they were dropped in silence:
                # the block ignored [music=] entirely, so a cue written inside a
                # parallel section simply never played.
                for rel_ms, midx in block_cues:
                    if midx <= len(music_files) and midx in music_configs:
                        fpath = music_files[midx - 1]
                        dur_sec, vol_db = music_configs[midx]
                        at_ms = block_start_ms + rel_ms
                        music_to_apply.append((at_ms, fpath, dur_sec, vol_db))
                        print(f"  [*] Music #{midx} at {at_ms/1000:.1f}s "
                              f"(inside the parallel block): "
                              f"{os.path.basename(fpath)}")
                    else:
                        print(f"  [!] Music #{midx} cued in the parallel block "
                              f"but not declared — ignored")
                last_audio        = mixed_audio
                last_sentence_pos = position_ms - block_dur_ms

                sentence_count += n_sentences
                elapsed_total   = time.time() - start_time
                pct = int(100 * sentence_count / total_sentences) if total_sentences else 0
                t_parallel = time.time() - t_parallel_start
                print(f"      [*] [{pct:3d}%] [{sentence_count}/{total_sentences}] "
                      f"{int(t_parallel)}s | "
                      f"Elapsed: {timedelta(seconds=int(elapsed_total))}")
                step_done += n_sentences
                print(f"[PROGRESS={step_done}/{total_steps}]")

            continue  # i already advanced past [/parallel]

        # ── Pause ────────────────────────────────────────────────────────────
        elif segment.startswith('[pause='):
            match = re.search(r'\[pause=([\d.]+)s?(?:,start)?\]', segment)
            if match:
                duration    = float(match.group(1))
                is_adjusted = ',start' in segment

                if is_adjusted and last_audio is not None:
                    elapsed      = (position_ms - last_sentence_pos) / 1000.0
                    adjusted_pause = duration - elapsed
                    if adjusted_pause > 0:
                        voice_audio += AudioSegment.silent(duration=int(adjusted_pause * 1000))
                        position_ms += int(adjusted_pause * 1000)
                        print(f"  [*]  Adjusted pause: speech={elapsed:.2f}s + silence={adjusted_pause:.2f}s = TOTAL {duration:.2f}s [OK]")
                    else:
                        print(f"  [*]  Adjusted pause: speech already >= {duration}s")
                else:
                    voice_audio += AudioSegment.silent(duration=int(duration * 1000))
                    position_ms += int(duration * 1000)
                    print(f"  [*]  Pause {duration}s")

        # ── XTTS params block  {N, seed, ...}  ───────────────────────────────
        elif segment.startswith('{') and segment.endswith('}'):
            voice_num, new_params = xtts_block_params(
                segment, xtts_params_by_voice, DEFAULT_XTTS_PARAMS.copy())
            if voice_num and voice_num <= len(voice_files):
                xtts_params_by_voice[voice_num] = new_params
                if voice_num == current_voice:
                    current_xtts_params = new_params
                    sv = new_params.get('seed')
                    if sv is not None:
                        random.seed(sv); np.random.seed(sv); torch.manual_seed(sv)
                        if torch.cuda.is_available(): torch.cuda.manual_seed_all(sv)
                print(f"  [*]  XTTS params voice {voice_num}: "
                      f"seed={new_params['seed']} "
                      f"trim={new_params['trim_start']:.0f}/{new_params['trim_end']:.0f}ms "
                      f"fade={new_params['fade_in']:.0f}/{new_params['fade_out']:.0f}ms "
                      f"temp={new_params['temperature']} "
                      f"top_k={new_params['top_k']:.0f} top_p={new_params['top_p']} "
                      f"rep_pen={new_params['repetition_penalty']} "
                      f"len_pen={new_params['length_penalty']}")
            elif voice_num:
                print(f"  [!]  Voice #{voice_num} not available")

        # ── Audio bracket  [N, ...]  ──────────────────────────────────────────
        elif segment.startswith('[') and ',' in segment or \
             (segment.startswith('[') and len(segment) > 1 and segment[1].isdigit()):
            voice_num, config = parse_voice_config(segment)
            if voice_num:
                if voice_num > len(voice_files) or not voice_files[voice_num - 1]:
                    raise ScriptError(f'No references assigned to voice {voice_num}')
                current_voice   = voice_num
                current_config  = config
                current_xtts_params = xtts_params_by_voice.get(
                    voice_num, xtts_params_by_voice.get(0, DEFAULT_XTTS_PARAMS.copy())
                )
                sv = current_xtts_params.get('seed')
                if sv is not None:
                    random.seed(sv); np.random.seed(sv); torch.manual_seed(sv)
                    if torch.cuda.is_available(): torch.cuda.manual_seed_all(sv)
                print(f"  [*] Voice {current_voice}: speed={config['speed']}x "
                      f"vol={config['volume']:+.0f}dB "
                      f"lang={config['language'].upper()} | "
                      f"trim={current_xtts_params['trim_start']:.0f}/"
                      f"{current_xtts_params['trim_end']:.0f}ms "
                      f"fade={current_xtts_params['fade_in']:.0f}/"
                      f"{current_xtts_params['fade_out']:.0f}ms "
                      f"rep_pen={current_xtts_params['repetition_penalty']} "
                      f"len_pen={current_xtts_params['length_penalty']} "
                      f"seed={sv}")

        # ── Punctual music  [music=N]  ──────────────────────────────────────
        elif segment.startswith('[music='):
            match = re.search(r'\[music=(\d+)\]', segment)
            if match:
                idx = int(match.group(1))
                if idx <= len(music_files) and idx in music_configs:
                    fpath   = music_files[idx - 1]
                    dur_sec, vol_db = music_configs[idx]
                    music_to_apply.append((position_ms, fpath, dur_sec, vol_db))
                    dur_str = f"{dur_sec}s" if dur_sec else "full"
                    print(f"  [*] Music #{idx} at {position_ms/1000:.1f}s: "
                          f"{os.path.basename(fpath)} ({dur_str}, {vol_db} dB)")

        # ── Text sentence ─────────────────────────────────────────────────────
        elif not segment.startswith('['):
            sentence_count += 1
            t_sentence_start = time.time()
            last_sentence_pos = position_ms

            clean = clean_text(segment)
            print(f"  [*] [Voice {current_voice}] "
                  f"[{current_config['speed']}x, {current_config['volume']:+.0f}dB] "
                  f"{clean[:40]}{'...' if len(clean) > 40 else ''}")

            audio = render_sentence(
                clean, current_voice, voice_files, tts_instances,
                current_config, current_xtts_params, temp_file
            )
            if audio is not None:
                last_audio   = audio
                voice_audio += audio
                voice_audio += AudioSegment.silent(duration=150)
                position_ms += len(audio) + 150

                t_sentence = time.time() - t_sentence_start
                times_per_sentence.append(t_sentence)
                avg_time      = sum(times_per_sentence) / len(times_per_sentence)
                remaining_est = avg_time * (total_sentences - sentence_count)
                elapsed_total = time.time() - start_time
                pct = int(100 * sentence_count / total_sentences) if total_sentences else 0

                # Human-readable progress (sentence-based)
                print(f"      [*] [{pct:3d}%] [{sentence_count}/{total_sentences}] "
                      f"{int(t_sentence)}s | "
                      f"Elapsed: {timedelta(seconds=int(elapsed_total))} | "
                      f"ETA: {timedelta(seconds=int(remaining_est))}")
                print(f"      [*] Duration: {len(audio)/1000:.2f}s")

                # GUI progress marker (covers ALL phases incl. post-processing)
                step_done += 1
                print(f"[PROGRESS={step_done}/{total_steps}]")

        i += 1

    # ── Mix music ────────────────────────────────────────────────────────────
    print(f"\n[*] Mixing music...")
    final_audio = voice_audio

    if music_to_apply:
        for pos_ms, fpath, dur_sec, vol_db in music_to_apply:
            try:
                music = AudioSegment.from_file(fpath) + vol_db
                if dur_sec:
                    music = music[:int(dur_sec * 1000)]
                final_audio = final_audio.overlay(music, position=pos_ms)
                dur_str = f"{dur_sec}s" if dur_sec else f"{len(music)/1000:.1f}s"
                print(f"   [OK] {os.path.basename(fpath)} at {pos_ms/1000:.1f}s ({dur_str})")
            except Exception as e:
                print(f"   [!]  Error: {e}")
    step_done += 1
    print(f"[PROGRESS={step_done}/{total_steps}]")

    if ambient_file and ambient_vol is not None:
        print(f"   [*] Ambient track: {os.path.basename(ambient_file)}...")
        try:
            ambient = AudioSegment.from_file(ambient_file) + ambient_vol
            total_dur = len(final_audio)
            looped    = AudioSegment.empty()
            while len(looped) < total_dur:
                looped += ambient
            looped      = looped[:total_dur]
            final_audio = looped.overlay(final_audio)
            print(f"   [OK] Applied ({len(looped)/1000:.1f}s, {ambient_vol} dB)")
        except Exception as e:
            print(f"   [!]  Error: {e}")
    step_done += 1
    print(f"[PROGRESS={step_done}/{total_steps}]")

    print(f"\n[*] Saving...")
    written = export_final(final_audio, output_file, mp3_bitrate, mp3_mode)
    print(f"   [OK] {written}")
    step_done += 1
    print(f"[PROGRESS={step_done}/{total_steps}]")

    duration = len(final_audio) / 1000
    total_elapsed = time.time() - start_time
    print(f"\n[OK] Done - VERSION 22 - PARALLEL VOICE OVERLAY")
    print(f"[*] {output_file}")
    print(f"[*] Audio length   : {int(duration // 60)}min {int(duration % 60)}s")
    print(f"[*] Total elapsed  : {timedelta(seconds=int(total_elapsed))}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 4:
        print("Usage: python guided_meditation_generator_v23.py script.txt output.(wav|mp3|flac|ogg) voice1.wav [voice2.wav ...] [music...] [--mp3-bitrate 192] [--mp3-mode cbr|vbr]")
        print("Explicit roles: script.txt output.wav --voice 1 ref-a.wav ref-b.wav [--voice 2 ref-c.wav] [--ambient bed.wav] [--sound bell.wav] [--voice-takes 1..5] [--take-guard 0..5] [--match-prosody [--prosody-strength 1..100]]")
        print("\nVERSION 23 - gpt_cond_len/chunk_len/sound_norm_refs + reverb/noise_gate/pan/limiter + parallel overlay")
        print("\nAUDIO bracket syntax:")
        print("  [N, LANG, speed, vol, eq_low, eq_mid, eq_high, hp, lp, NR, comp, de-ess]")
        print("  [1, FR, 0.85, +1, -5, +1, -1, 90, 9000, 0.3, 0.4, 0.2]")
        print("  [2, EN, 0.90, -3]                   # only speed and volume")
        print("  [1]                                  # just switch voice")
        print("\nXTTS params block (curly braces) — 9 or 11 values:")
        print("  {N, seed, trim_start, trim_end, fade_in, fade_out, temp, top_k, top_p}           <- v20 (still valid)")
        print("  {N, seed, trim_start, trim_end, fade_in, fade_out, temp, top_k, top_p, rep_pen, len_pen}  <- v21/v22 (still valid)")
        print("  {N, seed, trim_start, trim_end, fade_in, fade_out, temp, top_k, top_p, rep_pen, len_pen, gpt_cond_len, gpt_cond_chunk_len, sound_norm_refs}  <- v23")
        print("  {1, 42, 110, 255, 150, 300, 0.65, 50, 0.85, 5.0, 1.0, 60, 4, 0}")
        print("  {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}   # all defaults")
        print("")
        print("AUDIO bracket v23 (16 values):")
        print("  [N, LANG, speed, vol, eq_low, eq_mid, eq_high, hp, lp, NR, comp, de-ess, reverb, noise_gate, pan, limiter]")
        print("  [1, FR, 0.85, +1, -5, +1, -1, 90, 9000, 0.3, 0.4, 0.2, 0.3, -40, 0, 1]")
        print("\nPARALLEL block syntax (NEW v22):")
        print("  [parallel]                          # simultaneous, no offset")
        print("  [parallel, offset=1.5s]             # voice 2 starts 1.5s after voice 1")
        print("  {1, ...} [1, FR, ...] Phrase voice 1.")
        print("  {2, ...} [2, FR, ...] Phrase voice 2.")
        print("  [/parallel]")
        print("\nDefault XTTS config:")
        for k, v in DEFAULT_XTTS_PARAMS.items():
            print(f"  {k}: {v}")
        print("\nDefault audio config:")
        for k, v in DEFAULT_AUDIO_CONFIG.items():
            print(f"  {k}: {v}")
        sys.exit(1)

    import argparse as _ap

    # Pull out scalar render options before parsing the legacy "--" voice separator.
    _raw = sys.argv[1:]
    _mp3_args, _other_args = [], []
    _i = 0
    while _i < len(_raw):
        option, equals, _ = _raw[_i].partition('=')
        if option == '--match-prosody':
            _mp3_args.append(_raw[_i])
            _i += 1
        elif option in ('--mp3-bitrate', '--mp3-mode', '--voice-takes', '--take-guard',
                        '--prosody-strength'):
            _mp3_args.append(_raw[_i])
            _i += 1
            if not equals and _i < len(_raw):
                _mp3_args.append(_raw[_i])
                _i += 1
        else:
            _other_args.append(_raw[_i])
            _i += 1

    _parser = _ap.ArgumentParser(add_help=False)
    _parser.add_argument('--mp3-bitrate', type=int, default=192,
                         choices=[128, 160, 192, 256, 320])
    _parser.add_argument('--mp3-mode', default='cbr', choices=['cbr', 'vbr'])
    _parser.add_argument('--voice-takes', type=int, choices=range(1, 6), default=1)
    _parser.add_argument('--take-guard', type=int, choices=range(0, 6), default=3)
    _parser.add_argument('--match-prosody', action='store_true')
    _parser.add_argument('--prosody-strength', type=int, choices=range(1, 101), default=100,
                         metavar='1..100')
    _known = _parser.parse_args(_mp3_args)
    global TAKE_GUARD_RETRIES, MATCH_PROSODY
    MATCH_PROSODY = _known.prosody_strength / 100.0 if _known.match_prosody else 0.0
    TAKE_GUARD_RETRIES = _known.take_guard
    mp3_bitrate = _known.mp3_bitrate
    mp3_mode    = _known.mp3_mode

    input_file  = _other_args[0]
    output_file = resolve_output_path(_other_args[1])
    audio_files = _other_args[2:]

    if not audio_files:
        print("[!] At least one voice file is required!")
        sys.exit(1)

    print("[*] Parsing audio files...")
    voice_files, ambient_file, music_files = parse_audio_files(audio_files)

    if not voice_files:
        print("[!] No voice files detected!")
        sys.exit(1)

    # Read input text (try UTF-8, then fallback encodings)
    text = None
    for encoding in ('utf-8', 'windows-1252', 'latin-1'):
        try:
            with open(input_file, 'r', encoding=encoding) as f:
                text = f.read()
            break
        except UnicodeDecodeError:
            print(f"[!]  {encoding} failed, trying next encoding...")
        except FileNotFoundError:
            print(f"[!] Input file not found: {input_file}")
            sys.exit(1)

    if text is None:
        print("[!] Could not read input file (encoding issue).")
        sys.exit(1)

    render_options = dict(mp3_bitrate=mp3_bitrate, mp3_mode=mp3_mode)
    if _known.voice_takes > 1:
        render_options['voice_takes'] = _known.voice_takes
    try:
        generate_meditation(text, output_file, voice_files, ambient_file, music_files, **render_options)
    except ScriptError as exc:
        print(f"[ERR] {exc}")
        sys.stdout.flush()
        sys.exit(1)

    # Flush stdout and exit hard: os._exit(0) skips Python's normal teardown,
    # which prevents XTTS/torch/CUDA shutdown logs from scrolling past the
    # final "Total elapsed" line in the GUI console.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
