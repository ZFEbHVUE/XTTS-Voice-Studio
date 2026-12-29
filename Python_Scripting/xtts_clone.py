#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xtts_clone.py — correct XTTS v2 generation that actually honours the cloning knobs.

Some Coqui versions overwrite cloning keyword arguments in the high-level
`TTS.tts_to_file()` path with their model configuration. The effective reference
durations then depend on that configuration rather than the requested settings.

This module uses the documented low-level path instead:
  latents = model.get_conditioning_latents(audio_path, gpt_cond_len,
                                           gpt_cond_chunk_len, max_ref_length,
                                           sound_norm_refs)
  out     = model.inference(text, lang, *latents, temperature=..., ...)

Benefits: every cloning knob takes effect, max_ref_len is exposed, and the
latents are computed once per voice (not once per line) — faster and consistent.

It runs on the original TTS 0.22.0 and on the coqui-tts fork (0.28): the calls
are the same; check_engine() names the package in use and stops early when the
fork's environment lacks spacy, and generate() works around a beam-search
regression of the fork's transformers (see _beam_vocabulary).

API:
  tts, model = load_xtts(device)
  lat = compute_latents(model, speaker_wav, gpt_cond_len=30, max_ref_len=30, ...)
  generate(model, "texte", "fr", lat, out_path, temperature=0.65, ...)
"""

import os
import tempfile
import numpy as np
from xtts_settings import validate

XTTS_SR = 24000   # XTTS v2 output sample rate


def engine_versions():
    """The XTTS package installed, and the libraries its sampling depends on:
    {'package': 'coqui-tts' | 'TTS' | None, 'version', 'transformers', 'torch'}.
    The same seed gives other audio when any of these changes."""
    from importlib import metadata

    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None
    info = {'package': None, 'version': None}
    for dist in ('coqui-tts', 'TTS'):
        if version(dist):
            info = {'package': dist, 'version': version(dist)}
            break
    info.update(transformers=version('transformers'), torch=version('torch'))
    return info


def engine_label(info=None):
    info = info or engine_versions()
    return (f"{info.get('package') or 'no XTTS package'} {info.get('version') or ''}".strip()
            + f" (transformers {info.get('transformers')}, torch {info.get('torch')})")


def check_engine(verbose=True):
    """Say which XTTS package runs and stop before the model loads when it
    cannot split sentences: coqui-tts no longer installs spacy, which
    enable_text_splitting=True (every tool here) needs."""
    import importlib.util
    info = engine_versions()
    if verbose:
        print(f"[*] XTTS engine: {engine_label(info)}")
    if importlib.util.find_spec('spacy') is None:
        raise RuntimeError("spacy is not installed, and XTTS needs it to split sentences "
                           "(enable_text_splitting). Install it in this environment: "
                           "pip install spacy")
    return info


def load_xtts(device=None):
    import torch
    check_engine()
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if os.getenv("XTTS_STUDIO_MODEL"):
        from studio_model import load_local
        return load_local(os.environ["XTTS_STUDIO_MODEL"], device)
    from TTS.api import TTS
    tts = TTS('tts_models/multilingual/multi-dataset/xtts_v2').to(device)
    return tts, tts.synthesizer.tts_model


def compute_latents(model, speaker_wav, gpt_cond_len=30, gpt_cond_chunk_len=4,
                    max_ref_len=30, sound_norm_refs=False, speaker_ref_len=0,
                    ref_trim_db=0):
    """Precompute (gpt_cond_latent, speaker_embedding), honouring every knob.

    gpt_cond_chunk_len must be <= gpt_cond_len (XTTS asserts this).
    """
    paths = speaker_wav if isinstance(speaker_wav, (list, tuple)) else [speaker_wav]
    if not paths:
        raise ValueError('At least one voice reference is required')
    paths = [os.fspath(p) for p in paths]
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Voice reference not found: {path}')
    p = validate(dict(gpt_cond_len=gpt_cond_len,
                      gpt_cond_chunk_len=gpt_cond_chunk_len,
                      max_ref_len=max_ref_len, sound_norm_refs=sound_norm_refs,
                      speaker_ref_len=speaker_ref_len, ref_trim_db=ref_trim_db))
    options = dict(
        audio_path=list(paths),
        gpt_cond_len=p['gpt_cond_len'],
        gpt_cond_chunk_len=p['gpt_cond_chunk_len'],
        max_ref_length=p['max_ref_len'],
        sound_norm_refs=bool(p['sound_norm_refs']),
    )
    # Coqui's source moves audio to the GPU before calling librosa.trim.
    # Prepare this documented operation on CPU instead, cap THEN trim as in
    # the native path, and let XTTS load the resulting float WAV normally.
    with tempfile.TemporaryDirectory(prefix='xtts_conditioning_') as directory:
        def prepared(call_options):
            if not p['ref_trim_db']:
                return call_options
            import librosa
            import soundfile as sf
            from scipy.signal import resample_poly
            from math import gcd
            result = []
            cap = call_options['max_ref_length']
            for index, path in enumerate(paths):
                y, sr = sf.read(path, always_2d=False, dtype='float32')
                if y.ndim == 2:
                    y = y.mean(axis=1)
                if sr != 22050:
                    divisor = gcd(int(sr), 22050)
                    y = resample_poly(y, 22050//divisor, int(sr)//divisor)
                y = y[:int(cap*22050)]
                y, _ = librosa.effects.trim(y, top_db=p['ref_trim_db'])
                if len(y) < 22050/3 or not np.isfinite(y).all() or np.max(np.abs(y)) < 1e-6:
                    raise ValueError('Reference trimming left no usable conditioning audio')
                out = os.path.join(directory, f'ref_{cap}_{index}.wav')
                sf.write(out, y, 22050, subtype='FLOAT')
                result.append(out)
            return dict(call_options, audio_path=result)

        latents = model.get_conditioning_latents(**prepared(options))
        if p['speaker_ref_len'] and p['speaker_ref_len'] != p['max_ref_len']:
            # Replace ONLY the speaker embedding; GPT prosody stays identical.
            speaker_options = dict(options, max_ref_length=p['speaker_ref_len'],
                                   gpt_cond_len=1, gpt_cond_chunk_len=1)
            speaker = model.get_conditioning_latents(**prepared(speaker_options))[1]
            return latents[0], speaker
        return latents


def _beam_vocabulary(model):
    """Size beam search by the audio codes XTTS scores.

    Recent transformers (the 4.57 that coqui-tts 0.28 requires) reshape the
    beam scores with the generation config's vocab_size. XTTS sets that to its
    longest audio sequence (605 + 3 = 608), while its head scores 1026 audio
    codes: num_beams > 1 then stops with "shape '[1, 1216]' is invalid for
    input of size 2052". transformers 4.33 (with TTS 0.22) took the size from
    the scores themselves, which is the value given here.
    """
    gpt = getattr(model, 'gpt', None)
    head = getattr(gpt, 'mel_head', None)
    codes = getattr(head, 'out_features', None)
    config = getattr(getattr(gpt, 'gpt_inference', None), 'config', None)
    if codes and config is not None and getattr(config, 'vocab_size', None) != codes:
        config.vocab_size = int(codes)


def set_seed(seed):
    """Seed every RNG involved in generation. Convention: the CALLER passes
    None to leave generation unseeded; any integer — INCLUDING 0 — is a valid
    seed. The old `if seed > 0` guard silently skipped seed 0, so every 'seed 0'
    result was unseeded and unreproducible (it scored differently on every run
    while all other seeds were stable), and could still be picked as a winner.
    """
    if seed is None:
        return
    seed = validate({'seed': seed})['seed']
    if seed is None:
        return
    import torch, random
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate(model, text, lang, latents, out_path,
             temperature=0.65, length_penalty=1.0, repetition_penalty=5.0,
             top_k=50, top_p=0.85, speed=1.0, enable_text_splitting=True,
             seed=None, num_beams=1, do_sample=True, typical_p=1.):
    """Generate one clip from precomputed latents and write a 24 kHz WAV.
    num_beams>1 uses deterministic beam search. With one beam,
    do_sample=False selects greedy decoding. Text splitting is enabled by
    default to keep long texts within XTTS's token limit."""
    p = validate(dict(seed=seed, temp=temperature, len_pen=length_penalty,
                      rep_pen=repetition_penalty, top_k=top_k, top_p=top_p,
                      num_beams=num_beams, do_sample=do_sample, typical_p=typical_p))
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Text to generate must not be empty')
    if not np.isfinite(float(speed)) or float(speed) <= 0:
        raise ValueError('speed must be finite and greater than zero')
    import soundfile as sf
    if seed is not None:
        set_seed(seed)
    gpt_cond_latent, speaker_embedding = latents
    nb = p['num_beams']
    ds = bool(p['do_sample'])
    if nb > 1 and ds:
        # num_beams>1 together with do_sample=True routes HF to `beam_sample`
        # (sampled beam search), which produces inf/nan probabilities with the
        # XTTS GPT and triggers an unrecoverable CUDA device-side assert.
        # Beam search is meaningful DETERMINISTIC anyway — that is the only mode
        # where length_penalty does anything — so force it.
        ds = False
    hf_options = {'typical_p': p['typical_p']} if ds and p['typical_p'] < 1 else {}
    if nb > 1:
        _beam_vocabulary(model)
    out = model.inference(
        text, lang.lower().split('-')[0],
        gpt_cond_latent, speaker_embedding,
        temperature=float(temperature),
        length_penalty=float(length_penalty),
        repetition_penalty=float(repetition_penalty),
        top_k=int(top_k),
        top_p=float(top_p),
        do_sample=ds,
        num_beams=nb,
        speed=float(speed),
        enable_text_splitting=bool(enable_text_splitting),
        **hf_options,
    )
    wav = np.asarray(out['wav'], dtype=np.float32).squeeze()
    if wav.ndim != 1 or not wav.size or not np.isfinite(wav).all():
        raise ValueError('XTTS produced empty, non-mono or non-finite audio')
    audio_config = getattr(getattr(model, 'config', None), 'audio', None)
    sr = (audio_config.get('output_sample_rate', XTTS_SR)
          if isinstance(audio_config, dict)
          else getattr(audio_config, 'output_sample_rate', XTTS_SR))
    sf.write(out_path, wav, int(sr))
    return out_path


__all__ = ['load_xtts', 'compute_latents', 'generate', 'set_seed', 'XTTS_SR',
           'engine_versions', 'engine_label', 'check_engine']
