"""Reference-guided prosody for dry, single-speaker XTTS speech.

A reference contributes measurements only; no reference samples are inserted.
Matched words allow local pitch targets. Unrelated text uses statistics only.
"""
import argparse
import copy
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.fft import dct
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist


def _praat():
    try:
        import parselmouth as pm
    except ImportError as exc:
        raise RuntimeError("Install praat-parselmouth in the Studio environment.") from exc
    return pm


def _mono(x):
    return x if x.ndim == 1 else np.mean(x, axis=1)


def _resample(x, rate, target=16000):
    div = math.gcd(rate, target)
    return signal.resample_poly(x, target // div, rate // div) if rate != target else x


def _quiet(x, rate):
    """Only edit existing, low-energy, internal gaps. Ignore breaths and edges."""
    hop = max(1, round(rate * .01))
    frames = x[:len(x)//hop*hop].reshape(-1, hop)
    db = 10*np.log10(1e-14 + np.mean(frames**2, axis=1))
    top = np.percentile(db, 90)
    mask = db < min(-40., top-33.)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [(a * hop/rate, b * hop/rate) for a, b in edges
            if 13 <= b-a <= 130 and a >= 10 and b <= len(db)-10
            and db[max(0,a-45):a].max() > top-17 and db[b:b+45].max() > top-17]


def _formants(snd, times, ceiling):
    """Robust Burg estimates over voiced frames; unreliable frames are absent."""
    fm = snd.to_formant_burg(time_step=.01, maximum_formant=ceiling)
    sample = times[::max(1, len(times)//700)]
    values = np.array([[fm.get_value_at_time(i, t) for i in (1, 2, 3)] for t in sample])
    valid = np.all(np.isfinite(values), axis=1)
    valid &= ((values > [175, 520, 1350]) & (values < [1150, 3400, 4450])).all(axis=1)
    valid &= (np.diff(values, axis=1) > 160).all(axis=1)
    if valid.sum() < 8:
        return None
    return np.median(values[valid], axis=0).round(1).tolist()


def _ending(times, notes, boundary):
    """Represent the final voiced ~180 ms, including the direction of the glide."""
    end = times.searchsorted(boundary+.01)
    if end < 7 or boundary-times[end-1] > .24:
        return None
    start = times.searchsorted(times[end-1]-.18)
    recent = np.flatnonzero(np.diff(times[start:end]) > .075)
    if len(recent):
        start += int(recent[-1])+1
    if end-start < 7:
        return None
    return slice(start, end), float(np.median(notes[end-3:end])-np.median(notes[start:start+3]))


class Analysis:
    def __init__(self, x, rate, ceiling=None):
        self.x, self.rate = np.ascontiguousarray(_mono(x), dtype=float), rate
        self.duration = len(x)/rate
        if not np.isfinite(self.x).all() or self.duration < .28 or rate < 8000:
            raise ValueError("Use finite, single-speaker speech of at least 0.28 s at 8 kHz or above.")
        pm = _praat()
        self.sound = pm.Sound(self.x, sampling_frequency=rate)
        pitch = self.sound.to_pitch(time_step=.01, pitch_floor=70., pitch_ceiling=450.)
        hz = pitch.selected_array['frequency']
        voiced = hz > 0
        if voiced.sum() < 16:
            raise ValueError("Too little voiced speech for a reliable pitch match.")
        med = np.median(hz[voiced])
        voiced &= (hz > med * .57) & (hz < med * 1.76)
        if voiced.sum() < 16:
            raise ValueError("Unstable pitch track.")
        self.t = pitch.xs()[voiced]
        self.st = 12*np.log2(hz[voiced])
        self.mid = float(np.median(self.st))
        self.span = float(np.ptp(np.percentile(self.st, [10, 90])))
        self.gaps = _quiet(self.x, rate)
        self.ends = [_ending(self.t, self.st, p) for p in [a for a, b in self.gaps]+[self.t[-1]]]
        self.ceiling = min(ceiling or (5500 if med >= 165 else 5000), rate*.48)
        self.formants = _formants(self.sound, self.t, self.ceiling)

    def summary(self):
        return dict(duration_s=round(self.duration, 4), median_hz=round(2**(self.mid/12), 2),
                    range_st=round(self.span, 2), voiced_frames=len(self.st),
                    pauses_ms=[round((b-a)*1000) for a,b in self.gaps],
                    endings_st=[round(e[1], 2) if e else None for e in self.ends],
                    f1_f2_f3_hz=self.formants, formant_ceiling_hz=self.ceiling)


def _features(p):
    """20 ms spectral-envelope landmarks for monotone, same-text alignment."""
    x = _resample(p.x, p.rate)
    z = np.lib.stride_tricks.sliding_window_view(x, 640)[::320]
    spectrum = np.abs(np.fft.rfft(z*np.hanning(640), 1024))**2
    bands = 700*np.expm1(np.linspace(0, np.log1p(7600/700), 34))
    w = np.interp(np.linspace(0, 8000, 513), bands, np.arange(len(bands)))
    filters = np.maximum(1.-abs(w[:, None]-np.arange(1,33)), 0.)
    env = dct(np.log(1e-9+spectrum@filters), type=2, norm='ortho')[:,1:14]
    env = (env-env.mean(0))/np.maximum(env.std(0), .25)
    power = 10*np.log10(1e-9+np.mean(z*z, axis=1))
    strength = np.clip((power-np.percentile(power, 90))/14, -3., 0.)
    return np.column_stack((env, strength*1.6))


def _align(src, ref):
    """Constrain warping to short paired utterances. No large DTW grids."""
    if max(ref.duration, src.duration) > 32 or not .58 < src.duration/ref.duration < 1.72:
        return None
    a, b = _features(src), _features(ref)
    n, m = len(a), len(b)
    cost = cdist(a, b)
    # Steps (1,1), (2,1) and (1,2) prevent a vowel collapsing onto a single frame.
    dp = np.full((n+2,m+2), np.inf)
    dp[1,1] = 0.
    back = np.zeros((n,m), dtype=np.uint8)
    for i in range(n):
        low, high = max(0, int(i*m/n)-max(20,m//5)), min(m, int(i*m/n)+max(20,m//5)+1)
        prev = np.stack((dp[i+1,low+1:high+1], dp[i,low+1:high+1]+2.,
                         dp[i+1,low:high]+2.))
        back[i,low:high] = np.argmin(prev, axis=0)
        dp[i+2,low+2:high+2] = np.min(prev, axis=0)+cost[i,low:high]
    if not np.isfinite(dp[-1,-1]):
        return None
    i,j = n-1,m-1
    path = []
    while i>=0 and j>=0:
        path.append((i,j))
        di,dj = ((1,1),(2,1),(1,2))[back[i,j]]
        i,j = i-di,j-dj
    u,v = np.array(path[::-1]).T
    # Compare against a background of unrelated frame pairs, excluding quiet frames.
    active = (a[u,-1] > -2.7) & (b[v,-1] > -2.7)
    if active.sum() < 12:
        return None
    contrast = np.median(cost[u[active],v[active]]) / max(np.median(cost[::4,::4]), 1e-6)
    if contrast > .86:
        return None
    return (.02*(u+1),.02*(v+1)), float(contrast)


def _linked_gaps(src, ref, mapping):
    if not mapping:
        return {}
    links, last = {}, -1
    for i,(a,b) in enumerate(src.gaps):
        predicted = np.interp((a+b)/2, *mapping)
        options = [(abs(predicted-(c+d)/2), j) for j,(c,d) in enumerate(ref.gaps) if j>last]
        if options and min(options)[0] < .19:
            _, last = min(options)
            links[i] = last
    return links


def _curve(src, ref, mapping, links, amount, melody):
    """Match location and spread in log frequency, then shape voiced endings."""
    shift = float(np.clip(ref.mid-src.mid, -5., 5.))
    ratio = float(np.clip(ref.span/src.span, .72, 1.38)) if min(src.span, ref.span) > .7 else 1.
    scale = 1.+melody*(ratio-1.)
    base = src.mid+shift+(src.st-src.mid)*scale
    desired = base.copy()
    if mapping:
        mapped = np.interp(src.t, *mapping)
        local = np.interp(mapped, ref.t, ref.st)
        # Keep some of the original motion, especially near unvoiced consonants.
        desired += .62*melody*np.clip(local-base, -4., 4.)
    ends = {}
    for i, ending in enumerate(src.ends):
        if not ending:
            continue
        sl, delta = ending
        if mapping:
            j = len(ref.gaps) if i == len(src.gaps) else links.get(i)
            if j is None or not ref.ends[j]:
                continue
            other, slope = ref.ends[j]
            shape = ref.st[other]
            x = np.linspace(0, 1, len(src.t[sl]))
            curve = np.interp(x, np.linspace(0,1,len(shape)), shape)
            weight = np.minimum(x*3, 1.) * melody
            desired[sl] += weight*(curve-desired[sl])
        else:
            # Do not impose the reference's punctuation on unrelated words.
            same = [e[1] for e in ref.ends if e and e[1]*delta > 0 and abs(e[1])>.4]
            if not same or abs(delta) < .45:
                continue
            slope = float(np.median(same))
            change = np.clip(slope-delta*scale, -2.5, 2.5)
            desired[sl] += np.linspace(0,1,len(src.t[sl]))*change*melody
        ends[i] = slope
    difference = desired-src.st
    # Smooth corrections within voiced runs only, never across a silence.
    for block in np.split(np.arange(len(src.t)), np.where(np.diff(src.t)>.05)[0]+1):
        difference[block] = gaussian_filter1d(difference[block], 1.4, mode="nearest")
    limit = 11.5 if mapping else 6.
    return np.clip(difference, -limit, limit)*amount, ends, scale


def _synth(src, offsets):
    """Praat overlap-add changes the pitch tier without moving the spectral envelope."""
    call = _praat().praat.call
    if np.max(abs(offsets)) < .07:
        return src.x.copy()
    obj = call(src.sound, "To Manipulation", .01, 70., 450.)
    old = call(obj, "Extract pitch tier")
    new = call("Create PitchTier", "matched", 0., src.duration)
    count = call(old, "Get number of points")
    if not count:
        raise ValueError("No pitch tier available.")
    for i in range(1, count+1):
        t = call(old, "Get time from index", i)
        hz = call(old, "Get value at index", i)
        step = np.interp(t, src.t, offsets)
        call(new, "Add point", t, float(np.clip(hz*2**(step/12), 68., 470.)))
    call([new, obj], "Replace pitch tier")
    y = call(obj, "Get resynthesis (overlap-add)").values[0].copy()
    if len(y) != len(src.x) or not np.isfinite(y).all():
        raise ValueError("Invalid pitch resynthesis.")
    level = np.sqrt(np.mean(src.x**2)/max(np.mean(y**2), 1e-15))
    if not .65 < level < 1.55:
        raise ValueError("Unstable pitch resynthesis level.")
    return y*min(level, .977/max(np.max(abs(y)), 1e-9))


def _deviation(a, b):
    if a.formants is None or b.formants is None:
        return None
    return (np.array(a.formants)-b.formants).round(1).tolist()


def _cost(candidate, src, ref, ends, local_target):
    if src.formants and not candidate.formants:
        return None
    cost = abs(candidate.mid-ref.mid) + .38*abs(candidate.span-ref.span)
    if local_target is not None:
        observed = np.interp(src.t, candidate.t, candidate.st)
        cost += .43*float(np.mean(np.minimum(abs(observed-local_target), 6.)))
    errors = []
    for i, slope in ends.items():
        end = _ending(candidate.t,candidate.st,src.gaps[i][0] if i<len(src.gaps) else src.t[-1])
        errors.append(min(9.,abs(slope-end[1])) if end else 6.)
    if errors:
        cost += .38*float(np.mean(errors))
    # Formants are weak cues for unrelated texts. Penalise spectral drift
    # relative to the input, rather than trying to retune vowels directly.
    if src.formants and candidate.formants:
        drift = np.abs(np.array(_deviation(candidate,src))/src.formants)
        if max(drift) > .18:
            return None
        cost += 2.*float(np.mean(drift))
        if ref.formants:
            cost += float(np.mean(np.abs(np.array(_deviation(candidate,ref))/ref.formants)))
    if not .76 < len(candidate.st)/len(src.st) < 1.26:
        return None
    return float(cost)


def _refine_endings(src, measured, offsets, ends, strength):
    """Compensate for residual glide errors, without resampling an already shifted take."""
    adjustment = np.zeros_like(offsets)
    for i, slope in ends.items():
        boundary = src.gaps[i][0] if i < len(src.gaps) else src.t[-1]
        end = _ending(measured.t, measured.st, boundary)
        if not end:
            continue
        sl, original = src.ends[i]
        error = original + strength*(slope-original) - end[1]
        if abs(error) < .6:
            continue
        # If the tail is near the shift limit, lift/lower the onset instead.
        delta = np.clip(error, -2.6, 2.6)*strength
        tail = np.median(offsets[sl][-3:])
        limit = strength*11.5
        change = np.clip(.55*delta, -limit-tail, limit-tail)
        u = np.clip((src.t-src.t[sl][0])/(src.t[sl][-1]-src.t[sl][0]),0.,1.)
        curve = change-delta*(.5+.5*np.cos(np.pi*u))
        window = np.clip(1.-np.maximum(src.t[sl][0]-src.t,src.t-src.t[sl][-1])/.065,0.,1.)
        adjustment += curve*window
    if not adjustment.any():
        return None
    return np.clip(offsets+adjustment, -11.5*strength, 11.5*strength)


def _edit_pauses(x, rate, gaps, ref, links, paired, strength):
    """Cut or pad the middle of quiet gaps only, leaving both speech edges intact."""
    if not ref.gaps or not gaps or strength <= 0:
        return x, []
    changes = []
    target = np.median([b-a for a,b in ref.gaps])
    for i,(a,b) in reversed(list(enumerate(gaps))):
        if paired and i not in links:
            continue
        if paired:
            c,d = ref.gaps[links[i]]
            target = d-c
        length = b-a
        limit = .52 if paired else min(.16, length*.4)
        delta = round(np.clip(strength*(target-length), -limit, limit)*rate)
        if abs(delta) < rate*.025:
            continue
        k = round(.5*(a+b)*rate)
        fade = round(.008*rate)
        # Soft joins in the low energy region; preserve at least 100 ms.
        if delta < 0:
            drop = min(-delta, round((length-.10)*rate))
            start = k-(drop+fade)//2
            window = np.linspace(0.,1.,fade)
            blend = (1-window)*x[start:start+fade]+window*x[start+drop:start+drop+fade]
            x = np.concatenate((x[:start],blend,x[start+drop+fade:]))
            delta = -drop
        else:
            ramp = np.linspace(1.,0.,fade)
            x = np.concatenate((x[:k-fade],x[k-fade:k]*ramp,np.zeros(delta),
                                x[k:k+fade]*ramp[::-1],x[k+fade:]))
        changes.append(dict(start_s=round(float(a),4), before_ms=round(length*1000),
                            after_ms=round((length+delta/rate)*1000)))
    return x, changes[::-1]


# Script mode: how far one sentence may stay from the voice's own centre, and
# from the reference's range, before it is corrected. Pulling every sentence onto
# the reference median made a 68-sentence reading monotone (sentence medians
# spread over 0.20 semitone instead of 1.47).
KEEP_ST = 1.
KEEP_RANGE = (.75, 1.33)
SETTLED_ST = .35


def sentence_target(src, ref, centre):
    """The reference, moved to where THIS sentence should sit.

    centre is the median pitch of the voice over the sentences read so far. The
    offset between that centre and the reference is the voice's error and is
    removed; the sentence's own distance to the centre is intonation and is kept,
    up to KEEP_ST. Same idea for the range: anything inside KEEP_RANGE is kept.
    """
    goal = copy.copy(ref)
    goal.mid = ref.mid + float(np.clip(src.mid-centre, -KEEP_ST, KEEP_ST))
    if ref.span > .7:
        goal.span = float(np.clip(src.span, KEEP_RANGE[0]*ref.span, KEEP_RANGE[1]*ref.span))
    return goal


def match(x, rate, ref, same_words=False, strength=1., pauses=True, centre=None):
    """Return a separate waveform and a report. Scores are not speaker similarity.

    centre: a function giving the voice's centre from this take's median pitch
    (both in semitones), for a script read sentence by sentence; see
    sentence_target. None matches this take to the reference directly.
    """
    if not 0 <= strength <= 1:
        raise ValueError("Strength must be between 0 and 1.")
    data = np.asarray(x, dtype=float)
    mono = _mono(data)
    if data.ndim == 2:
        # Keep pan on dual mono. Do not mix independent stereo content down.
        gains = (mono @ data)/max(mono @ mono,1e-12)
        if np.linalg.norm(data-mono[:,None]*gains) > .025*np.linalg.norm(data):
            raise ValueError("Use a dry mono or panned mono voice, not a stereo mix.")
    src = Analysis(mono, rate, ref.ceiling)
    voice = ref
    if centre is not None:
        ref = sentence_target(src, voice, centre(src.mid))
        if (not pauses and abs(ref.mid-src.mid) < SETTLED_ST
                and abs(ref.span-src.span) < .05):
            summary = src.summary()
            return data.copy(), dict(
                mode="voice profile", requested_same_words=False, alignment_contrast=None,
                strength=strength, reference=voice.summary(), before=summary, after=summary,
                original_cost=None, selected_cost=None, selected="original", trials=[],
                pause_edits=[], pauses_enabled=False,
                before_minus_reference_hz=_deviation(src, voice),
                after_minus_reference_hz=_deviation(src, voice), formant_drift_hz=None)
    aligned = _align(src, ref) if same_words else None
    mapping = aligned[0] if aligned else None
    links = _linked_gaps(src, ref, mapping)
    target_delta, ends, _ = _curve(src,ref,mapping,links,1.,1.)
    target = src.st+target_delta if mapping else None
    initial = _cost(src, src, ref, ends, target)
    best, winner, y = initial, "original", mono
    chosen = None
    trials = []
    for label, amount, melody in (("soft", .68, .55), ("centre", 1., 0.),
                                  ("balanced", 1., .62), ("full", 1., 1.),
                                  ("range fit", 1., 1.), ("ending fit", 1., 1.)):
        if label == "ending fit":
            if not mapping or chosen is None:
                continue
            previous, winning_offsets, scale = chosen
            offsets = _refine_endings(src, previous, winning_offsets, ends, strength)
            if offsets is None:
                continue
        else:
            offsets, _, scale = _curve(src, ref, mapping, links, amount*strength, melody)
        if label == "range fit":
            # Local contour blending can flatten peaks. Re-centre and re-scale
            # the full proposal, not the waveform of an already shifted trial.
            proposal = src.st+target_delta
            span = float(np.ptp(np.percentile(proposal, [10,90])))
            if min(span, ref.span) < .7 or abs(span-ref.span) < .12:
                continue
            scale = float(np.clip(ref.span/span, .77, 1.26))
            goal = src.mid+np.clip(ref.mid-src.mid, -5., 5.)
            proposed = goal + (proposal-np.median(proposal))*scale - src.st
            limit = 11.5 if mapping else 6.
            offsets = np.clip(proposed, -limit, limit)*strength
        if not mapping and label == "balanced":
            continue
        if max(abs(offsets)) < .07:
            continue
        row = dict(name=label, range_factor=round(1+strength*amount*(scale-1),3),
                   max_shift_st=round(float(max(abs(offsets))),3))
        trials.append(row)
        try:
            candidate = _synth(src,offsets)
            measured = Analysis(candidate,rate,ref.ceiling)
            cost = _cost(measured,src,ref,ends,target)
        except (ValueError, RuntimeError) as exc:
            row["rejected"] = str(exc)
            continue
        if cost is None:
            row["rejected"] = "Unstable voicing or formant drift"
            continue
        row["cost"] = round(cost,4)
        if cost < best-.015:
            best, winner, y = cost, label, candidate
            chosen = measured, offsets, scale
    y, changes = _edit_pauses(y,rate,src.gaps,ref,links,bool(mapping),strength if pauses else 0.)
    if data.ndim == 2:
        y = y[:,None]*gains
    if changes or winner != "original":
        y = y/max(1.,np.max(abs(y))/.989)
    else:
        y = data.copy()
    after = Analysis(y,rate,ref.ceiling) if changes or winner != "original" else src
    report = dict(mode="same words" if mapping else "voice profile", requested_same_words=same_words,
                  alignment_contrast=round(aligned[1],3) if aligned else None,
                  strength=strength, reference=voice.summary(), before=src.summary(), after=after.summary(),
                  original_cost=round(initial,4), selected_cost=round(best,4), selected=winner,
                  trials=trials, pause_edits=changes, pauses_enabled=pauses,
                  before_minus_reference_hz=_deviation(src,ref), after_minus_reference_hz=_deviation(after,ref),
                  formant_drift_hz=_deviation(after,src))
    return y, report


def _source(path, interval=None):
    """Use at most one minute of the supplied reference, never a joined artificial gap."""
    import soundfile as sf
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        start, stop = interval or (0., len(source)/rate)
        if not (0 <= start < stop and start < len(source)/rate):
            raise ValueError("Invalid reference interval.")
        source.seek(round(start*rate))
        x = source.read(round(min(60.,stop-start)*rate))
    return _mono(x), rate


def reference_profile(paths, interval=None):
    if len(paths) == 1:
        return Analysis(*_source(paths[0], interval))
    # Pool frame distributions, without measuring joins as pauses.
    if interval:
        raise ValueError("A paired excerpt requires one reference.")
    profiles = []
    for path in paths:
        x, rate = _source(path)
        try:
            profiles.append(Analysis(x,rate))
        except ValueError:
            continue
    if not profiles:
        raise ValueError("No reference contains enough voiced speech.")
    from types import SimpleNamespace
    pitches = np.concatenate([p.st for p in profiles])
    formants = [p.formants for p in profiles if p.formants]
    center = float(np.median(pitches))
    span = float(np.ptp(np.percentile(pitches, [10,90])))
    fm = np.median(formants,axis=0).round(1).tolist() if formants else None
    return SimpleNamespace(mid=center, span=span, formants=fm,
                           ceiling=float(np.median([p.ceiling for p in profiles])),
                           ends=[e for p in profiles for e in p.ends],
                           gaps=[g for p in profiles for g in p.gaps],
                           summary=lambda:dict(median_hz=round(2**(center/12),2), range_st=round(span,2),
                                               f1_f2_f3_hz=fm, clips=len(profiles)))


def _line(report):
    ref, before, after = (report[k] for k in ("reference","before","after"))
    return (f"[Prosody] {report['mode']} | {report['selected']} | "
            f"F0 {before['median_hz']} -> {after['median_hz']} Hz (ref {ref['median_hz']}) | "
            f"range {before['range_st']} -> {after['range_st']} st (ref {ref['range_st']}) | "
            f"{len(report['pause_edits'])} pause edits")


def _filename(path):
    path = Path(path)
    if path.suffix.casefold() != ".wav":
        raise ValueError("Select a WAV output file.")
    name = path
    i = 1
    while name.exists() or name.with_suffix(".json").exists():
        i += 1
        name = path.with_name(f"{path.stem}_{i}.wav")
    return name


def match_file(source, references, output=None, same_words=False, strength=1., pauses=True,
               interval=None, profile=None):
    import soundfile as sf
    if same_words and len(references) != 1:
        raise ValueError("Local alignment requires a single reference.")
    source = Path(source)
    dest = _filename(output or source.with_name(source.stem+"_prosody.wav"))
    profile = profile or reference_profile(references,interval)
    with sf.SoundFile(source) as audio:
        rate = audio.samplerate
        if len(audio)/rate > 120:
            raise ValueError("Match individual voice takes of up to 120 seconds, before music mixing.")
        x = audio.read()
    y, report = match(x,rate,profile,same_words,strength,pauses)
    if same_words and report["mode"] != "same words":
        print("[!] Alignment not reliable or too long. Used the voice profile only.")
    report.update(source=str(source.resolve()), references=[str(Path(f).resolve()) for f in references],
                  interval_s=interval, output=str(dest.resolve()))
    message = json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)
    with dest.open("xb") as wav:
        sf.write(wav,y,rate,format="WAV",subtype="PCM_24")
    with dest.with_suffix(".json").open("x",encoding="utf-8") as file:
        file.write(message+"\n")
    print(_line(report))
    for k in ("reference","before","after"):
        print(f"  {k:9s} F1/F2/F3 (Hz): {report[k]['f1_f2_f3_hz']} | gaps (ms): "
              f"{report[k].get('pauses_ms','pooled')} | endings (st): {report[k].get('endings_st','pooled')}")
    print("PROSODY_READY: "+str(dest.resolve()), flush=True)
    return report


@lru_cache(maxsize=8)
def _profile(fingerprints):
    return reference_profile([f[0] for f in fingerprints])


# Median pitch of every sentence already read, per voice (one generator run).
_READ = {}


def _voice_centre(key):
    def centre(mid):
        read = _READ.setdefault(key, [])
        read.append(mid)
        return float(np.median(read))
    return centre


def match_segment(segment, fingerprints, strength=1., voice=None):
    """Generator hook: after take selection, before any explicit pause or mix.

    Corrects the voice's pitch and range, not the reading: sentences keep their
    differences (sentence_target), and the pauses stay as XTTS and the [] speed
    made them -- the reference says nothing about where another text pauses.
    """
    from pydub import AudioSegment
    try:
        profile = _profile(fingerprints)
        x = np.asarray(segment.get_array_of_samples(), dtype=float)/(2**(8*segment.sample_width-1))
        if segment.channels > 1:
            x = x.reshape(-1, segment.channels)
        y, report = match(x, segment.frame_rate, profile, strength=strength, pauses=False,
                          centre=_voice_centre((voice, fingerprints)))
        print(_line(report))
        if report['selected'] == 'original' and not report['pause_edits']:
            return segment
        data = np.rint(np.clip(y*32768.,-32768,32767)).astype("<i2").tobytes()
        return AudioSegment(data=data,sample_width=2,frame_rate=segment.frame_rate,channels=segment.channels)
    except (ValueError,RuntimeError,ImportError,OSError) as exc:
        print(f"[!] Prosody skipped; kept the voice take: {exc}")
        return segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("reference")
    parser.add_argument("--output")
    parser.add_argument("--same-words",action="store_true")
    parser.add_argument("--strength",type=float,default=1.)
    parser.add_argument("--keep-pauses",action="store_true")
    args = parser.parse_args()
    try:
        match_file(args.source,[args.reference],args.output,args.same_words,args.strength,not args.keep_pauses)
    except (OSError,ValueError,ImportError,RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
