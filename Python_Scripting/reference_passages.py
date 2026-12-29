"""Optional, paired XTTS reference auditions. Never change the scoring target."""
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np


MAX_RENDERS = 30  # current + three cuts + the cuts together, 3 seeds x 2 texts


def _read_mono(path):
    from scipy.io import wavfile

    try:
        rate, samples = wavfile.read(path)
    except ValueError:
        # Also accept encodings read by Studio but not by scipy.io.wavfile.
        import soundfile
        samples, rate = soundfile.read(path, dtype="float32")
    kind = samples.dtype.kind
    if kind in "iu":
        scale = 2 ** (8 * samples.dtype.itemsize - 1)
        samples = (samples.astype(np.float32) - (scale if kind == "u" else 0)) / scale
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if samples.ndim != 1 or not np.isfinite(samples).all() or rate <= 0:
        raise ValueError("Invalid audio samples or sample rate")
    return rate, samples.astype(np.float32, copy=False)


def _write(path, rate, samples):
    from scipy.io import wavfile

    wavfile.write(path, rate, np.rint(np.clip(samples * 32768, -32768, 32767)).astype("<i2"))


def make_passages(source, directory):
    """Choose one separate window per region, favouring active audio and quiet cuts.

    This is energy screening, not speaker separation or a speech detector. Work
    on the curated file when available. Do not concatenate scattered syllables.
    """
    rate, audio = _read_mono(source)
    frame = max(1, round(0.020 * rate))
    count = len(audio) // frame
    regions = 3 if count * frame >= 18 * rate else 2
    region = count // regions
    if region * frame < 6 * rate:
        return []
    frames = audio[:count * frame].reshape(count, frame)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    loud = np.percentile(rms, 90)
    if loud < 10 ** (-58 / 20):
        return []
    active = rms > max(10 ** (-58 / 20), loud * 10 ** (-30 / 20))
    clipped = (np.abs(frames) >= .999).mean(axis=1)
    width = min(region, int(12 * rate / frame))
    prefix = np.r_[0, np.cumsum(active)]
    clip_prefix = np.r_[0., np.cumsum(clipped)]
    passages = []
    for i in range(regions):
        lo, hi = i * count // regions, (i + 1) * count // regions
        starts = np.arange(lo, hi - width + 1)
        ends = starts + width
        fill = (prefix[ends] - prefix[starts]) / width
        overload = (clip_prefix[ends] - clip_prefix[starts]) / width
        edges = (rms[starts] + rms[ends - 1]) / loud
        quality = fill - .08 * edges - 12 * overload
        usable = (fill >= .40) & (overload < .01)
        if not usable.any():
            continue
        start = int(starts[np.argmax(np.where(usable, quality, -np.inf))]) * frame
        stop = start + width * frame
        cut = audio[start:stop].copy()
        fade = max(1, round(.010 * rate))
        ramp = .5 - .5 * np.cos(np.linspace(0, np.pi, fade))
        cut[:fade] *= ramp
        cut[-fade:] *= ramp[::-1]
        name = f"passage_{i+1}.wav"
        _write(Path(directory) / name, rate, cut)
        passages.append(dict(file=name, start_s=start / rate, end_s=stop / rate))
    return passages


def _review(base, trial):
    """Paired heuristic, not a significance test or a confidence interval."""
    def matrix(rows, key):
        return np.asarray([[d[key] for d in r["details"]] for r in rows], dtype=float)

    scores = matrix(trial, "score")
    gain = scores - matrix(base, "score")
    identity = matrix(trial, "identity") - matrix(base, "identity")
    speech = matrix(trial, "accent") - matrix(base, "accent")
    if gain.shape != (3, 2) or not np.isfinite([gain, identity, speech]).all():
        raise ValueError("Incomplete paired measurements")
    per_seed = gain.mean(axis=1)
    threshold = max(.005, float(np.std(per_seed, ddof=1)) / math.sqrt(len(per_seed)))
    reasons = []
    if gain.mean() <= threshold or (per_seed > 0).sum() < 2 or gain.mean(axis=0).min() < 0:
        reasons.append("score gain too small or inconsistent")
    if identity.mean() < .005 or identity.mean(axis=0).min() < -.01:
        reasons.append("speaker similarity not confirmed")
    if any('wespeaker' in d.get('expression', {}) for r in base for d in r['details']):
        def wespeaker(rows):
            return np.array([d.get('expression', {}).get('wespeaker', np.nan)
                             for r in rows for d in r['details']])
        change = wespeaker(trial) - wespeaker(base)
        if not np.isfinite(change).all() or change.mean() < -.005 or change.min() < -.035:
            reasons.append("second speaker model disagrees")
    if speech.mean() < -.02 or speech.min() < -.08:
        reasons.append("pronunciation regression")
    wer_base, wer_trial = matrix(base, "wer"), matrix(trial, "wer")
    paired = np.isfinite(wer_base)
    if paired.any() and (not np.isfinite(wer_trial[paired]).all()
                         or (wer_trial[paired] - wer_base[paired]).mean() > .02):
        reasons.append("word error rate increased or missing")
    return dict(score=float(scores.mean()), gain=float(gain.mean()), bar=threshold,
                identity_gain=float(identity.mean()), pronunciation_gain=float(speech.mean()),
                seed_gains=per_seed.tolist(), sentence_gains=gain.mean(axis=0).tolist(),
                rejected_because=reasons)


def _listen_pair(directory, a, b):
    """Match only the listening copies, never the scored audio or references."""
    for i, (da, db) in enumerate(zip(a["details"], b["details"]), 1):
        pair = [_read_mono(d["wav"]) for d in (da, db)]
        levels = [math.sqrt(np.mean(np.square(x, dtype=np.float64))) for _, x in pair]
        if min(levels) <= 0:
            raise ValueError("Silent audition")
        common = min([.08] + [.95 * level / np.max(np.abs(x))
                              for level, (_, x) in zip(levels, pair)])
        for label, (rate, x), level in zip(("A_current", "B_alternative"), pair, levels):
            _write(directory / f"{label}_{i}.wav", rate, x * (common / level))


def _audition_settings(row, refs):
    # The listening copies are raw, with matched RMS. Do not quietly trim or
    # fade the ends when reusing their conditioning in a new Studio session.
    from xtts_settings import format_block
    settings = dict(row["cond"], trim_start=0, trim_end=0, fade_in=0, fade_out=0)
    for key in ("seed", "temp", "top_p", "top_k", "rep_pen", "len_pen",
                "num_beams", "do_sample", "typical_p"):
        settings[key] = row[key]
    return dict(xtts_block=format_block(settings), references=list(refs))


def compare_passages(current, texts, seeds, tmpdir, evaluate):
    """Return a new conditioning only after scoring and saving durable clips."""
    def skip(reason):
        return current, dict(status="skipped", reason=reason, adopted=False)

    if len(current["refs"]) != 1:
        return skip("requires a single reference")
    texts = list(dict.fromkeys(texts))[:2]
    seeds = list(dict.fromkeys(seeds))[:3]
    if len(texts) != 2 or len(seeds) != 3:
        return skip("requires two search sentences and three distinct seeds")
    source = Path(current["refs"][0]).resolve()
    work = Path(tmpdir)
    try:
        cuts = make_passages(source, work)
    except (ImportError, ValueError, OSError, EOFError) as exc:
        return skip(f"reference could not be split: {exc}")
    if len(cuts) < 2:
        return skip("need at least two active, separate 6-12 s passages (12 s minimum)")
    print("\n  PASSAGE COMPARISON: same scoring reference, two search sentences, seeds", seeds)
    conditions = {"current": current}
    for group in [[cut] for cut in cuts] + [cuts]:
        name = "+".join(Path(c["file"]).stem for c in group)
        available = sum(min(current["max_ref_len"], c["end_s"] - c["start_s"]) for c in group)
        length = min(current["gpt_cond_len"], max(1, math.ceil(available - 1e-6)))
        conditions[name] = dict(current, refs=tuple(str(work / c["file"]) for c in group),
                                gpt_cond_len=length,
                                gpt_cond_chunk_len=min(length, current["gpt_cond_chunk_len"]))

    runs, reviews = {}, {}
    for name, cond in conditions.items():
        print(f"  [passages] {name}")
        rows = [evaluate(seed, texts, cond) for seed in seeds]
        if any(row is None for row in rows):
            return skip("incomplete comparison")
        runs[name] = rows
        if name != "current":
            reviews[name] = _review(runs["current"], rows)
    eligible = [name for name, r in reviews.items() if not r["rejected_because"]]
    choice = max(eligible or reviews, key=lambda n: reviews[n]["score"])
    adopted = bool(eligible)
    alternate = conditions[choice]
    output = None
    try:
        output = Path(tempfile.mkdtemp(prefix=source.stem + "_passages_", dir=source.parent))
        for cut in cuts:
            shutil.copyfile(work / cut["file"], output / cut["file"])
        _listen_pair(output, runs["current"][0], runs[choice][0])
        saved = tuple(str(output / Path(p).name) for p in alternate["refs"])
        selected = dict(alternate, refs=saved) if adopted else current
        report = dict(status="adopted" if adopted else "kept current", adopted=adopted,
                      source=str(source), directory=str(output), passages=cuts, seeds=seeds,
                      search_texts=texts, audition_seed=seeds[0], alternative=choice,
                      current_score=float(np.mean([r["score"] for r in runs["current"]])),
                      candidates=reviews, selected_refs=list(selected["refs"]),
                      auditions={
                          "A_current": _audition_settings(runs["current"][0], current["refs"]),
                          "B_alternative": _audition_settings(runs[choice][0], saved)})
        (output / "comparison.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    except (OSError, ValueError, ImportError) as exc:
        if output is not None:
            shutil.rmtree(output, ignore_errors=True)
        return skip(f"could not save audition: {exc}")
    return selected, report


def summary(report):
    if report["status"] == "skipped":
        return "Single-file passages skipped: " + report["reason"]
    name = report["alternative"]
    alt = report["candidates"][name]
    reason = "; ".join(alt["rejected_because"])
    return (f"Single-file passages: {report['status']}; B = {name}, "
            f"score {alt['gain']:+.4f}, identity {alt['identity_gain']:+.4f}"
            + (f" ({reason})" if reason else "") + f". Listen: {report['directory']}")
