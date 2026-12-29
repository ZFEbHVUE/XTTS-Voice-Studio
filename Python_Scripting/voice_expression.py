"""Reference-relative expression and speaker scores for XTTS Voice Studio.

All scores are ranking heuristics, not probabilities. Only compare takes of
the same sentences. Long script pauses, ambient audio and explicit cues never
enter the speech analysis.
"""
import math
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks, resample_poly

from reference_passages import _read_mono
from voice_fidelity import acoustic_profile, compare_profiles


def _read16(path):
    sr, samples = _read_mono(path)
    if sr != 16000:
        d = math.gcd(sr, 16000)
        samples = resample_poly(samples, 16000 // d, sr // d)
    if len(samples) < 3200 or not np.isfinite(samples).all() or np.max(np.abs(samples)) < .0001:
        raise ValueError(f"No usable speech: {path}")
    return samples.astype(np.float32, copy=False)


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _pitch(frames):
    """Normalised autocorrelation in small batches, one pitch estimate per hop."""
    lags = np.arange(32, 270)
    out = np.zeros(len(frames))
    for pos in range(0, len(frames), 256):
        x = frames[pos:pos+256].astype(float)
        x -= x.mean(axis=1, keepdims=True)
        fft = np.fft.rfft(x, 2048)
        cov = np.fft.irfft(fft * fft.conj(), 2048)[:, lags]
        e = np.pad(np.cumsum(x*x, axis=1), ((0, 0), (1, 0)))
        ac = cov / np.sqrt(np.maximum(e[:, x.shape[1]-lags] * (e[:, -1:] - e[:, lags]), 1e-18))
        mids = ac[:, 1:-1]
        local = (mids > ac[:, :-2]) & (mids >= ac[:, 2:])
        peaks = np.where(local, mids, -1.)
        strong = peaks >= np.maximum(.55, peaks.max(axis=1, keepdims=True) - .045)
        r = np.flatnonzero(strong.any(axis=1))
        k = strong.argmax(axis=1)[r] + 1
        left, mid, right = ac[r, k-1], ac[r, k], ac[r, k+1]
        delta = (left-right) / np.minimum(-1e-10, 2*(left-2*mid+right))
        out[pos+r] = 16000 / (lags[k] + delta)
    return out


def prosody(samples):
    """16 kHz mono. Internal pauses and weak noisy gaps are separate proxies."""
    x = np.asarray(samples, dtype=float)[:16000*60]
    if x.ndim != 1 or len(x) < 3200 or not np.isfinite(x).all():
        raise ValueError("Too little audio for prosody")
    frames = np.lib.stride_tricks.sliding_window_view(x, 640)[::160]
    db = 10*np.log10(np.maximum(1e-14, (frames**2).mean(axis=1)))
    top = float(np.percentile(db, 90))
    loud = db >= max(-73., top-28.)
    f0 = _pitch(frames)
    voiced = (f0 > 0) & loud
    if voiced.sum() < 10:
        raise ValueError("No stable voiced span for prosody")
    note = np.zeros(len(f0))
    note[voiced] = 12*np.log2(f0[voiced])
    centre = float(np.median(note[voiced]))
    voiced &= np.abs(note-centre) < 9
    start, stop = np.flatnonzero(voiced)[[0,-1]]
    duration = (stop-start+1)*.01
    smooth = np.interp(np.arange(len(f0)), np.flatnonzero(voiced), note[voiced])
    smooth = gaussian_filter1d(median_filter(smooth, 5), 2)
    lo, hi = np.percentile(smooth[voiced], [10, 90])
    movement, endings = [], []
    for a,b in _runs(voiced):
        if b-a >= 12:
            movement.extend(smooth[a+10:b] - smooth[a:b-10])
        if b-a >= 16 and (b >= stop or not voiced[b:b+18].any()):
            endings.append(float(smooth[b-3]-smooth[max(a+1,b-18)]))
    # Peaks in the voiced energy envelope approximate syllabic pulses. No
    # transcript is needed and the result is not a words-per-minute estimate.
    contour = gaussian_filter1d(np.where(voiced, np.maximum(db-top, -32), -32.), 2.8)
    peaks, _ = find_peaks(np.pad(contour, 1, constant_values=-35), distance=10,
                          prominence=3.0, height=-24.)
    silence, airy, gaps = 0., 0., []
    for a,b in _runs(~voiced):
        if a <= start or b >= stop+1 or b-a < 16:
            continue
        quiet = db[a:b] < top-16
        if quiet.mean() < .6:
            continue
        silence += .01*(b-a)
        gaps.append((b-a)*.01)
        # A soft, sustained aperiodic gap can be a breath, a fricative or noise.
        # Avoid claiming to detect an inhale from a single microphone channel.
        mid = db[a+3:b-3]
        if 19 <= b-a <= 115 and ((mid > top-39) & (mid < top-16)).mean() >= .65:
            airy += .01*(b-a)
    return dict(pitch_hz=float(2**(centre/12)), span_st=float(hi-lo),
                movement_st=float(np.percentile(np.abs(movement), 75)) if movement else None,
                ending_st=float(np.median(endings)) if endings else None,
                pulses_s=float(len(peaks)/max(.2, duration-silence)) if duration >= 1.2 else None,
                gap_fraction=float(silence/duration) if duration >= 2. else None,
                gap_s=float(np.median(gaps)) if gaps else None,
                breath_proxy=float(airy/duration) if duration >= 2. else None,
                duration_s=float(duration))


# Relative influence, then the scale of a meaningful deviation.
_FEATURES = dict(pitch_hz=(.21, 2.), span_st=(.19, 2.), movement_st=(.14, 1.),
                 ending_st=(.08, 2.), pulses_s=(.18, 1.35), gap_fraction=(.11, .13),
                 gap_s=(.05, .28), breath_proxy=(.04, .08))


def compare_prosody(target, actual):
    weights, costs, gaps = [], [], {}
    for k, (weight, scale) in _FEATURES.items():
        a, b = target.get(k), actual.get(k)
        if a is None or b is None:
            continue
        d = 12*math.log2(b/a) if k == 'pitch_hz' else b-a
        gaps['pitch_st' if k == 'pitch_hz' else k] = float(d)
        # Saturation limits the influence of a single erroneous F0 or pause.
        costs.append(weight*(1-math.exp(-.6*(d/scale)**2)))
        weights.append(weight)
    if not weights:
        raise ValueError("No comparable prosody measurements")
    return 1-sum(costs)/sum(weights), gaps


def unit(x):
    x = np.asarray(x, dtype=float).reshape(-1)
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm < 1e-10:
        raise ValueError("Invalid speaker embedding")
    return x/norm


class WeSpeaker:
    """VoxCeleb ResNet34-LM, CPU ONNX; no model code downloaded or executed."""
    REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
    FILE = "voxceleb_resnet34_LM.onnx"
    SHA256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"

    def __init__(self):
        import hashlib
        import onnxruntime as ort
        model = os.environ.get('XTTS_STUDIO_WESPEAKER_PATH')
        if not model:
            from huggingface_hub import hf_hub_download
            model = hf_hub_download(self.REPO, filename=self.FILE)
        if hashlib.sha256(Path(model).read_bytes()).hexdigest() != self.SHA256:
            raise RuntimeError("WeSpeaker weights differ from the verified ResNet34-LM release.")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = ort.InferenceSession(str(model), sess_options=opts, providers=['CPUExecutionProvider'])
        self.key = self.session.get_inputs()[0].name

    def embed(self, samples):
        import torch
        from torchaudio.compliance.kaldi import fbank
        x = samples[:16000*60]
        embeddings = []
        for part in np.array_split(x, max(1, math.ceil(len(x)/(16000*10)))):
            y = torch.from_numpy(np.ascontiguousarray(part, dtype=np.float32))[None, :] * 32768
            feat = fbank(y, num_mel_bins=80, frame_length=25., frame_shift=10.,
                         sample_frequency=16000., window_type='hamming', dither=0.)
            feat -= feat.mean(dim=0, keepdim=True)
            out = self.session.run(None, {self.key: feat.numpy()[None, :, :]})[0]
            embeddings.append(unit(out))
        return unit(np.mean(embeddings, axis=0))


class ExpressionJudge:
    """One fixed target, independent of the references being auditioned."""
    def __init__(self, refs, use_prosody=True, second=False, encoder=None):
        self.use_prosody = use_prosody
        self.encoder = (encoder or WeSpeaker()) if second else None
        self.refs = []
        for ref in refs:
            try:
                self.refs.append(self.profile(_read16(ref)))
            except ValueError as exc:
                raise ValueError(f"Bad expression target: {ref}: {exc}") from exc
        if not self.refs or not (use_prosody or second):
            raise ValueError("Select an expression metric and a voice reference")

    def profile(self, samples, spectrum=None):
        return (prosody(samples) if self.use_prosody else None,
                (spectrum or acoustic_profile(samples, 16000)) if self.use_prosody else None,
                self.encoder.embed(samples) if self.encoder else None)

    def evaluate(self, path):
        return self.measure(_read16(path))

    def measure(self, samples, spectrum=None):
        profile, spectrum, vector = self.profile(samples, spectrum)
        row = {}
        if self.use_prosody:
            matches = [compare_prosody(p, profile) for p, _, _ in self.refs]
            fine = [compare_profiles(s, spectrum, 0.) for _, s, _ in self.refs]
            row.update(prosody=float(np.mean([m[0] for m in matches])),
                       acoustic=float(np.mean([f['acoustic_score'] for f in fine])),
                       measured=profile, reference=[p for p, _, _ in self.refs],
                       differences=[m[1] for m in matches],
                       acoustic_gaps=[f['gaps'] for f in fine])
        if self.encoder:
            row['wespeaker'] = float(np.clip(np.dot(vector, unit(np.mean(
                [v for _, _, v in self.refs], axis=0))), -1., 1.))
        return row


def rank(original, row):
    """Update just the non-ASR part of a ranking. Never replace ECAPA in guards."""
    if row.get('invalid'):
        return 0.
    result = float(original)
    if 'wespeaker' in row:
        result = .65*result + .35*row['wespeaker']
    if 'prosody' in row:
        result = .65*result + .22*row['prosody'] + .13*row['acoustic']
    return result


def line(row):
    if row.get("invalid"):
        return "expression unavailable: " + row["invalid"]
    return ' '.join(f"{key}={row[key]:.3f}" for key in ('wespeaker', 'prosody', 'acoustic')
                    if key in row)


def options():
    return (os.getenv('XTTS_STUDIO_PROSODY') == '1', os.getenv('XTTS_STUDIO_SECOND') == '1')

