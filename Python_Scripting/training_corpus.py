"""Build a reviewable, single-speaker XTTS corpus from local recordings."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata

import numpy as np
from scipy.io import wavfile

RATE = 22050
FIELDS = ("split", "file", "text")
LANGS = "en es fr de it pt pl tr ru nl cs ar zh-cn hu ko ja hi".split()


def read_rows(manifest):
    with open(manifest, encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src, delimiter="\t")
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Expected TSV columns: split, file, text")
        rows = list(reader)
    if any(None in r or None in r.values() for r in rows):
        raise ValueError("Invalid metadata row; use only the three TSV columns.")
    return rows


def write_rows(manifest, rows):
    path = Path(manifest)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                     newline="", delete=False) as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    Path(out.name).replace(path)


def transcript_key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text.casefold()) if c.isalnum())


def clip_path(root, filename):
    p = (root / filename).resolve()
    if not p.is_relative_to(root.resolve()) or p.suffix.lower() != ".wav":
        raise ValueError(f"Expected a WAV inside this corpus: {filename}")
    return p


def check_corpus(manifest, max_batch=1):
    """Check all kept clips before any GPU work. Reject train/validation leaks."""
    path = Path(manifest).resolve()
    meta = json.loads((path.parent / "corpus.json").read_text(encoding="utf-8"))
    lang = meta["language"]
    if lang not in LANGS:
        raise ValueError(f"Unsupported language: {lang}")
    groups = {"train": [], "eval": []}
    durations = {"train": 0., "eval": 0.}
    by_text, digests = {}, set()
    for i, row in enumerate(read_rows(path), 2):
        split, text = row["split"].strip(), row["text"].strip()
        if split == "skip":
            continue
        if split not in groups:
            raise ValueError(f"Line {i}: split must be train, eval or skip.")
        key = transcript_key(text)
        if not key or len(text) > 180 or any(t in text for t in ("\n", "\t", "\r", "|")):
            raise ValueError(f"Line {i}: use plain, corrected speech (1-180 characters).")
        if by_text.setdefault(key, split) != split:
            raise ValueError(f"Line {i}: identical transcript in training and validation.")
        audio = clip_path(path.parent, row["file"])
        rate, samples = wavfile.read(audio)
        if rate != RATE or samples.ndim != 1 or samples.dtype != np.int16:
            raise ValueError(f"Line {i}: expected 22050 Hz mono PCM16.")
        if not 3.05 <= len(samples)/RATE <= 11:
            raise ValueError(f"Line {i}: expected 3.05-11 seconds per clip.")
        y = samples.astype(float)/32768
        if np.mean(y*y) < 1e-6 or np.mean(np.abs(y) >= .999) >= .01:
            raise ValueError(f"Line {i}: silent, too quiet or clipped. Correct it or mark skip.")
        digest = hashlib.sha256(samples.tobytes()).hexdigest()
        if digest in digests:
            raise ValueError(f"Line {i}: duplicate recording (also checked across splits).")
        digests.add(digest)
        durations[split] += len(y)/RATE
        groups[split].append(dict(audio_file=str(audio), text=text, language=lang,
                                  speaker_name="speaker", root_path=str(path.parent),
                                  audio_unique_name="studio#" + audio.stem))
    for split in groups:
        print(f"[Corpus] {split}: {len(groups[split])} clips, {durations[split]:.1f} s")
    if len(groups["train"]) < max(4, max_batch) or not groups["eval"]:
        raise ValueError("Keep at least four training clips, one full batch and one validation clip.")
    if durations["train"] < 300:
        print("[!] Short corpus: useful for testing the workflow, high risk of overfitting.")
    return groups, dict(language=lang, seconds=durations, clips={k:len(v) for k,v in groups.items()})


def _windows(words, duration):
    """Partition timed words, prefer phrase ends and never duplicate boundary audio."""
    words = [(float(a), float(b), t) for a,b,t in words
             if a is not None and b is not None and t.strip() and 0 <= a < b <= duration+.1]
    i, last = 0, 0.
    while i < len(words):
        start = max(last, words[i][0]-.12)
        j = i
        while j < len(words):
            a,b,_ = words[j]
            text = "".join(w[2] for w in words[i:j+1]).strip()
            if b-start > 10.55 or len(text) > 174:
                break
            j += 1
            rest = words[j][0]-b if j < len(words) else duration-b
            if (b-start >= 4 and (rest >= .35 or text.endswith((".", "!", "?", "。")))) or rest > 1.5:
                break
        if j == i:
            i += 1
            continue
        boundary = words[j][0] if j < len(words) else duration
        end = min(duration, words[j-1][1]+.18, boundary)
        if end-start >= 3.06:
            text = "".join(w[2] for w in words[i:j]).strip()
            yield start, end, " ".join(text.split())
        else:
            print(f"[!] Skipped short fragment at {start:.2f} s.")
        last, i = end, j


def prepare(files, root, language="fr", whisper="small"):
    """Use a .txt sidecar for ready-cut WAVs; otherwise transcribe locally."""
    lang = language.lower()
    if not files or lang not in LANGS:
        raise ValueError("Choose recordings and a supported language.")
    folder = Path(root).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    corpus = Path(tempfile.mkdtemp(prefix="corpus_", dir=folder))
    (corpus/"wavs").mkdir()
    rows, provenance, asr = [], {}, None
    print("[Corpus] Working folder:", corpus)
    for i, file in enumerate(files, 1):
        p = Path(file).resolve(strict=True)
        if not p.is_file():
            raise ValueError(f"Not a local recording: {p}")
        result = subprocess.run(["ffmpeg","-v","error","-nostdin","-i",str(p),
            "-vn","-ac","1","-ar",str(RATE),"-f","s16le","pipe:1"], capture_output=True)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace")[-600:])
        data = np.frombuffer(result.stdout, dtype="<i2")
        duration = len(data)/RATE
        sidecar = p.with_suffix(".txt")
        if sidecar.exists() and 3.05 <= duration <= 11:
            text = " ".join(sidecar.read_text(encoding="utf-8-sig").split())
            windows = [(0., duration, text)]
        else:
            if asr is None:
                from faster_whisper import WhisperModel
                asr = WhisperModel(whisper, device="cpu", compute_type="int8")
            from scipy.signal import resample_poly
            signal = resample_poly(data.astype(np.float32)/32768, 320, 441)
            segments, _ = asr.transcribe(signal, language=lang.split("-")[0], beam_size=5,
                         word_timestamps=True, condition_on_previous_text=False, vad_filter=True)
            words = [(w.start, w.end, w.word) for s in segments for w in (s.words or [])]
            windows = _windows(words, duration)
        for start,end,text in windows:
            name = f"wavs/clip_{len(rows)+1:05d}.wav"
            clip = data[round(start*RATE):round(end*RATE)]
            wavfile.write(corpus/name, RATE, clip)
            rows.append(dict(file=name, text=text, split="train"))
            provenance[name] = dict(source=str(p), start_s=start, end_s=end)
        print(f"[Corpus] {i}/{len(files)}: {p.name} -> {len(rows)} clips so far")
    if not rows:
        raise ValueError("No complete speech clips found. Use longer phrases or pre-cut WAV + TXT pairs.")
    # Keep whole transcript groups on one side. Reviewers can change the split.
    wanted = max(1, round(len(rows)*.1))
    held = {transcript_key(r['text']) for r in rows[-wanted:]}
    for r in rows:
        if transcript_key(r['text']) in held:
            r["split"] = "eval"
    path = corpus / "metadata.tsv"
    write_rows(path, rows)
    (corpus / "corpus.json").write_text(json.dumps(dict(language=lang, sources=provenance),
                         ensure_ascii=False, indent=2), encoding="utf-8")
    print("CORPUS_READY: " + str(path))
    return path

