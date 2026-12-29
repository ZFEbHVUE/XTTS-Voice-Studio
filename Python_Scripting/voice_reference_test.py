"""Compare two references and two sets of XTTS weights against a real utterance."""
import gc
import json
from pathlib import Path
import tempfile

import numpy as np

from reference_passages import _read_mono, _write
from studio_model import load_local, verify
from training_corpus import check_corpus, clip_path, read_rows


SEEDS = (42, 100)
CONDITIONING = dict(gpt_cond_len=12, gpt_cond_chunk_len=4, max_ref_len=30)


def _plan(trained, encoder):
    """Keep the original split. Never choose a reference using the target voice clip."""
    run = trained.parent
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    manifest = Path(settings["dataset"])
    if not manifest.is_file():
        raise ValueError(f"Restore the reviewed corpus to its original location: {manifest}")
    rows = read_rows(manifest)
    if rows != read_rows(run / "reviewed.tsv"):
        raise ValueError("The corpus changed since training. Restore the matching TSV or select a matching run.")
    groups, stats = check_corpus(manifest)
    target = groups["eval"][0]
    paths = [Path(row["audio_file"]) for row in groups["train"]]
    meta = json.loads((manifest.parent / "corpus.json").read_text(encoding="utf-8"))
    spans = {clip_path(manifest.parent, k): v for k, v in meta.get("sources", {}).items()}
    # Reuse the original file only if no held-out or skipped passage occurs
    # inside its conditioning window. Otherwise use the first training clip.
    first = paths[0]
    early, candidates = first, paths[1:]
    if all(clip_path(manifest.parent, r["file"]) in spans for r in rows):
        source = Path(spans[first]["source"])
        def in_window(path):
            part = spans[path]
            return (Path(part["source"]).resolve() == source.resolve()
                    and float(part["start_s"]) < CONDITIONING["max_ref_len"] + .05)
        outside = [p for p in paths if not in_window(p)]
        if (outside and source.is_file() and source.suffix.lower() in (".wav", ".flac")
                and all(r["split"].strip() == "train" or
                        not in_window(clip_path(manifest.parent, r["file"])) for r in rows)):
            early, candidates = source, outside

    print(f"[References] Checking {len(paths)} training clips on CPU.", flush=True)
    # With unit embeddings this is equivalent to ranking by mean cosine
    # against the other training clips, without building an N x N matrix.
    vectors = {p: encoder.embed(str(p)) for p in paths}
    centre = np.mean(list(vectors.values()), axis=0)
    alternative = max(candidates, key=lambda p: float(vectors[p] @ centre))
    return dict(reference_ab=str(early), reference_cd=str(alternative),
                target=target["audio_file"], text=target["text"], lang=stats["language"],
                model=str(trained), conditioning=CONDITIONING, seeds=list(SEEDS))


def _match_levels(folder, paths, index):
    """One gain target for all five listening copies, with peak headroom."""
    clips = {name: _read_mono(path) for name, path in paths.items()}
    rms = {name: float(np.sqrt(np.mean(signal.astype(float)**2)))
           for name, (_, signal) in clips.items()}
    if not all(np.isfinite(v) and v > 0 for v in rms.values()):
        raise ValueError("Silent or invalid recording in the listening test.")
    level = min([.08] + [.95 * rms[name] / np.max(np.abs(signal))
                         for name, (_, signal) in clips.items()])
    for name, (rate, signal) in clips.items():
        _write(folder / f"{name}_{index}.wav", rate, signal * (level / rms[name]))


def compare(model_dir):
    import torch
    import xtts_clone as xc
    from speaker_identity import SpeakerEncoder

    xc.check_engine()
    trained = verify(model_dir)
    original = verify(trained.parent / "base")
    encoder = SpeakerEncoder(device="cpu")
    plan = _plan(trained, encoder)
    print(f"[R] Recording: {plan['target']}\n[Text] {plan['text']}")
    print(f"[A/B] Reference: {plan['reference_ab']}\n[C/D] Reference: {plan['reference_cd']}")
    folder = Path(tempfile.mkdtemp(prefix="references_", dir=trained.parent))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outputs = [dict(R=plan["target"]) for _ in SEEDS]
    done = 0
    for root, labels in ((original, "AC"), (trained, "BD")):
        tts, model = load_local(root, device)
        for label, key in zip(labels, ("reference_ab", "reference_cd")):
            latents = xc.compute_latents(model, plan[key], **CONDITIONING)
            for i, seed in enumerate(SEEDS, 1):
                wav = str(folder / f"{label}_raw_{i}.wav")
                xc.generate(model, plan["text"], plan["lang"], latents, wav, seed=seed)
                outputs[i-1][label] = wav
                done += 1
                print(f"[PROGRESS={done}/{4*len(SEEDS)}] [{label}] seed {seed}", flush=True)
            del latents
        del tts, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    for i, paths in enumerate(outputs, 1):
        _match_levels(folder, paths, i)
    (folder / "test.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print("REFERENCES_READY: " + str(folder), flush=True)
    real = encoder.embed(plan["target"])
    scores = {}
    for seed, paths in zip(SEEDS, outputs):
        scores[seed] = {k: encoder.cosine(real, encoder.embed(paths[k])) for k in "ABCD"}
        print(f"[ECAPA vs R] seed {seed}: " +
              "  ".join(f"{k}={v:.3f}" for k, v in scores[seed].items()), flush=True)
    (folder / "ecapa.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return folder
