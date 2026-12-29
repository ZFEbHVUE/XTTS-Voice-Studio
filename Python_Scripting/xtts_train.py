"""Train the XTTS-v2 GPT with the Coqui 0.28 trainer, then verify a local export."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile


from studio_model import FILES, LAB, load_local
from training_corpus import LANGS, check_corpus, prepare


TRAIN_FILES = (*FILES, "mel_stats.pth", "dvae.pth")
GIB = 1024 ** 3


def memory_profile(torch, requested, allow_cpu=False):
    """Resolve the training strategy before loading the model or copying weights."""
    if requested == "cpu":
        if torch.cuda.is_available():
            raise RuntimeError("CPU mode needs a fresh xtts_train.py process with CUDA hidden.")
        return "cpu"
    if not torch.cuda.is_available():
        if allow_cpu and requested in ("auto", "full"):
            return "full"  # Preserve the original --allow-cpu CLI path.
        raise RuntimeError("No CUDA device available. Select CPU (slow) or use --profile cpu.")
    free, total = torch.cuda.mem_get_info()
    print(f"[CUDA] {torch.cuda.get_device_name()}: {free/GIB:.2f} GiB free / {total/GIB:.2f} GiB total.")
    if requested == "auto":
        return "low" if free < 8 * GIB else "full"
    return requested


def train_tail(model):
    """Limit autograd to the last transformer block, output norms and audio head."""
    gpt = model.xtts.gpt
    transformer = gpt.gpt
    if not len(transformer.h):
        raise ValueError("No XTTS transformer blocks found. Cannot run limited training.")
    model.requires_grad_(False)
    for module in (transformer.h[-1], transformer.ln_f, gpt.final_norm, gpt.mel_head):
        module.requires_grad_(True)
    transformer.config.use_cache = False  # Training only. Inference loads the base config.
    total = sum(p.numel() for p in model.parameters())
    active = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not 0 < active < total:
        raise RuntimeError("Failed to restrict training to the XTTS output layers.")
    print(f"[Train] Last GPT block + output norms + audio head: {active:,} / {total:,} trainable.",
          flush=True)
    return active


def base_weights(path):
    if path:
        root = Path(path).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download
        if os.environ.get("COQUI_TOS_AGREED") != "1":
            raise ValueError("Provide a local XTTS-v2 folder or use the Studio environment "
                             "after accepting the XTTS model terms.")
        root = Path(snapshot_download("tts-hub/XTTS-v2", allow_patterns=list(TRAIN_FILES)))
    for name in TRAIN_FILES:
        file = root/name
        if not file.is_file() or file.stat().st_size < 128:
            raise ValueError(f"Missing training asset: {file}")
    return root


def settings(base, run, args):
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainerConfig
    from TTS.tts.configs.xtts_config import XttsAudioConfig
    # Match the v2 tokenizer, acoustic tokens and conditioning scheme, not XTTS v1.
    model = GPTArgs(
        min_conditioning_length=66150, max_conditioning_length=132300,
        max_wav_length=255995, max_text_length=200,
        mel_norm_file=str(base/"mel_stats.pth"), dvae_checkpoint=str(base/"dvae.pth"),
        xtts_checkpoint=str(base/"model.pth"), tokenizer_file=str(base/"vocab.json"),
        gpt_num_audio_tokens=1026, gpt_start_audio_token=1024, gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True, gpt_use_perceiver_resampler=True,
        debug_loading_failures=True)
    audio = XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000)
    config = GPTTrainerConfig(
        output_path=str(run), run_name="studio", project_name="XTTS_Studio",
        model_args=model, audio=audio, epochs=args.epochs, batch_size=args.batch,
        eval_batch_size=1, batch_group_size=0, num_loader_workers=0,
        run_eval=True, print_step=5, plot_step=10000, save_step=10000,
        save_n_checkpoints=1, save_checkpoints=True, test_sentences=[],
        optimizer="AdamW", optimizer_wd_only_on_weights=True,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": .01},
        lr=args.lr, lr_scheduler="MultiStepLR",
        lr_scheduler_params={"milestones": [900000, 2700000, 5400000],
                             "gamma": .5, "last_epoch": -1})
    if hasattr(config, "num_eval_loader_workers"):
        config.num_eval_loader_workers = 0
    return config


def _snapshot(gpt):
    """Small CPU samples from all trainable tensors, independent of the optimiser."""
    return {key: p.detach().reshape(-1)[:128].float().cpu().clone()
            for key, p in gpt.named_parameters() if p.requires_grad}


def _export_state(run, model, initial):
    import torch
    # Only use a checkpoint from this fresh run. Do not copy optimiser state
    # or the training-only DVAE into the deployment bundle.
    files = sorted((p for p in run.rglob("best_model*.pth")
                    if p.is_file() and p.resolve().is_relative_to(run.resolve())),
                   key=lambda p:p.stat().st_mtime, reverse=True)
    state, source = None, "final epoch"
    if files:
        import pickle
        try:
            raw = torch.load(str(files[0]), weights_only=True, map_location="cpu")["model"]
            state = {k[len("xtts."):]:v for k,v in raw.items() if k.startswith("xtts.")}
            if not any(k.startswith("gpt.") for k in state):
                state = None
            else:
                source = files[0].name
        except (pickle.UnpicklingError, KeyError, RuntimeError) as exc:
            print(f"[!] Safe checkpoint read unavailable ({type(exc).__name__}).")
    if state is None:
        print("[!] Using the final trained epoch rather than a best checkpoint.")
        state = model.xtts.state_dict()
    changed = False
    for name, old in initial.items():
        key = "gpt." + name
        if key in state:
            now = state[key].detach().reshape(-1)[:128].float().cpu()
            if not torch.isfinite(now).all():
                raise ValueError("Non-finite GPT weights; refusing export.")
            if not torch.equal(now, old):
                changed = True
    if not changed:
        raise RuntimeError("No GPT parameter update detected. Check the corpus and training log.")
    print("[Train] Verified GPT weight changes. Export source:", source)
    return state, source


def _fit(run, groups, base, args):
    import torch
    from trainer import Trainer, TrainerArgs
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTTrainer
    config = settings(base, run, args)
    compact = args.profile in ("low", "cpu")
    if compact:
        config.optimizer_params["foreach"] = False
    if args.profile == "cpu":
        # Coqui's dataset module sets this to one on import.
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = GPTTrainer(config)
    if compact:
        train_tail(model)
    initial = _snapshot(model.xtts.gpt)
    # Reject oversized BPE sequences before a dataset worker retries them.
    tokenizer = model.xtts.tokenizer
    for split in groups.values():
        for item in split:
            ids = tokenizer.encode(item["text"], item["language"])
            if not ids or 0 in ids or 1 in ids or len(ids) >= config.model_args.max_text_length:
                raise ValueError("Check transcript length and unknown characters for " + item["audio_file"])
    trainer = Trainer(TrainerArgs(restore_path=None, skip_train_epoch=False, start_with_eval=False,
                                  grad_accum_steps=args.accumulate),
                      config, output_path=str(run), model=model,
                      train_samples=groups["train"], eval_samples=groups["eval"])
    if compact:
        # Coqui builds its two AdamW groups from all GPT parameters. Keep its
        # decay policy but remove frozen parameters before the first step.
        for optimizer in trainer.optimizer:
            names = getattr(optimizer, "_group_names", None)
            for i, group in enumerate(optimizer.param_groups):
                keep = [j for j, p in enumerate(group["params"]) if p.requires_grad]
                group["params"] = [group["params"][j] for j in keep]
                if names is not None:
                    names[i] = [names[i][j] for j in keep]
        if args.profile == "low":
            # Trainer moved everything to CUDA. The decoder is never used in
            # GPT training or validation (test_sentences=[]). Keep it in the export.
            model.xtts.hifigan_decoder.cpu()
            torch.cuda.empty_cache()
            print(f"[CUDA] Ready: {torch.cuda.memory_allocated()/GIB:.2f} GiB allocated.", flush=True)
    trainer.fit()
    if torch.cuda.is_available():
        print(f"[CUDA] Peak tensor memory: {torch.cuda.max_memory_allocated()/GIB:.2f} GiB.")
    if getattr(trainer, "total_steps_done", 1) < 1:
        raise RuntimeError("Trainer ended before the first step.")
    state, source = _export_state(run, model, initial)
    export = run / "staging"
    export.mkdir()
    for name in ("config.json", "vocab.json"):
        shutil.copyfile(base/name, export/name)
    # The 0.28 XTTS loader checks the type of checkpoint["config"].
    torch.save({"model": state, "config": json.loads((base/"config.json").read_text(
               encoding="utf-8"))}, str(export / "model.pth"))
    return source


def train(args):
    groups, stats = check_corpus(args.manifest, args.batch)
    if not 1 <= args.epochs <= 500 or not 1 <= args.batch <= 64 or not 1 <= args.accumulate <= 256:
        raise ValueError("Check epochs (1-500), batch (1-64) and accumulation (1-256).")
    if not math.isfinite(args.lr) or not 1e-8 <= args.lr <= 1e-4:
        raise ValueError("Learning rate must be between 1e-8 and 1e-4.")
    if len(groups["train"]) // args.batch < args.accumulate:
        raise ValueError("Not enough full batches. Lower gradient accumulation or batch size.")
    name = re.sub(r"[^\w.-]", "_", args.name.strip())[:48].strip("._")
    if not name:
        raise ValueError("Give this model a name.")
    from xtts_clone import check_engine
    engine = check_engine()
    if engine.get('package') != "coqui-tts" or not str(engine.get('version')).startswith('0.28.'):
        raise RuntimeError("Training requires the Studio coqui-tts 0.28 environment.")
    import torch
    requested = args.profile
    args.profile = memory_profile(torch, requested, args.allow_cpu)
    print(f"[Train] Memory profile: {requested} -> {args.profile}", flush=True)
    if args.profile in ("low", "cpu") and args.batch != 1:
        raise ValueError("Low VRAM and CPU profiles need Batch = 1. Use Accumulate for larger effective batches.")
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTTrainer
    from trainer import Trainer
    args.runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=name+"_", dir=args.runs)).resolve()
    print("[Train] Output:", run, flush=True)
    if shutil.disk_usage(run).free < 8 * 1024**3:
        raise RuntimeError("Less than 8 GiB free; make room for the training checkpoints and export.")
    source = base_weights(args.base)
    # Some Coqui releases convert old checkpoint metadata in place. Never point
    # a training job at the user's only copy or at a shared download cache.
    working = run / "base"
    working.mkdir()
    for file in TRAIN_FILES:
        shutil.copyfile(source/file, working/file)
    shutil.copyfile(args.manifest, run/"reviewed.tsv")
    meta = dict(name=name, engine=engine, dataset=str(Path(args.manifest).resolve()), corpus=stats,
                epochs=args.epochs, batch_size=args.batch, accumulate=args.accumulate, lr=args.lr,
                requested_profile=requested, training_profile=args.profile)
    (run/"settings.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[Train] Starting Coqui GPT fine-tuning", flush=True)
    try:
        checkpoint = _fit(run, groups, working, args)
    except (RuntimeError, SystemExit) as exc:
        # Trainer 0.4.0 prints the traceback, then exits with the error as context.
        cause = exc.__context__ if isinstance(exc, SystemExit) else exc
        if "cuda out of memory" in str(cause).lower():
            retry = "CPU (slow)" if args.profile == "low" else "Low VRAM"
            print(f"[ERR] CUDA memory exhausted. Select {retry}, Batch 1 and run Train GPT again. "
                  f"Keep the reviewed corpus: {args.manifest}", flush=True)
        raise
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[Train] Checking the inference bundle on CPU", flush=True)
    tts, model = load_local(run/"staging", "cpu")
    del tts, model
    gc.collect()
    meta.update(checkpoint=checkpoint, checked="strict CPU reload")
    (run/"staging"/"studio_model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run/"staging").rename(run/"export")
    print("MODEL_READY: " + str(run/"export"), flush=True)
    return run/"export"


def audition(args):
    """Same input, voice clip, text, controls and seed; only the weights differ."""
    import torch
    import xtts_clone as xc
    from reference_passages import _listen_pair
    from voice_expression import ExpressionJudge, line
    from speaker_identity import SpeakerEncoder
    from pron_score import PronScorer
    xc.check_engine()
    trained = Path(args.model).resolve()
    original = trained.parent/"base"
    if not (original/"model.pth").is_file():
        raise ValueError("Use an exported run with its original base folder to compare models.")
    phrases = [s.strip() for s in args.text.splitlines() if s.strip()]
    if not phrases or len(phrases) > 10 or any(len(s) > 210 for s in phrases):
        raise ValueError("Give 1-10 short test sentences, one per line (210 characters maximum).")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = Path(tempfile.mkdtemp(prefix="listen_", dir=trained.parent))
    print("[Listen] Output:", folder)
    pairs = []
    for label, root in (("A", original), ("B", trained)):
        tts, model = load_local(root, device)
        latents = xc.compute_latents(model, args.reference, gpt_cond_len=12,
                                    gpt_cond_chunk_len=4, max_ref_len=30)
        rows = []
        for i, sentence in enumerate(phrases, 1):
            path = folder / f"{label}_raw_{i}.wav"
            xc.generate(model, sentence, args.lang, latents, str(path), seed=args.seed)
            rows.append(dict(wav=str(path), text=sentence))
        pairs.append(dict(details=rows))
        del tts, model, latents
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _listen_pair(folder, pairs[0], pairs[1])
    print("AUDITION_READY: " + str(folder), flush=True)
    # Keep the audio even if a separate scoring model is not yet installed.
    enc = SpeakerEncoder(device="cpu")
    asr = PronScorer(device="cpu", model="small")
    ref = enc.embed(args.reference)
    judge = ExpressionJudge([args.reference], True, args.second_speaker)
    for label, side in zip(("A", "B"), pairs):
        for row in side["details"]:
            score = asr.score(row["wav"], lang=args.lang, target_text=row["text"])
            row.update(expression=judge.evaluate(row["wav"]),
                       ecapa=float(enc.cosine(ref, enc.embed(row["wav"]))),
                       wer=None if score.get("wer") is None else float(score["wer"]),
                       heard=score.get("text"))
            print(f"[{label}] ECAPA={row['ecapa']:.3f}, WER={row['wer']}, " + line(row["expression"]))
    (folder/"scores.json").write_text(json.dumps(
        dict(model=str(trained), reference=args.reference, seed=args.seed,
             language=args.lang, original=pairs[0], tuned=pairs[1]),
        ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def doctor():
    """Probe imports and the active runtime without fetching any model."""
    import importlib
    from xtts_clone import engine_versions
    engine = engine_versions()
    print("[Studio]", engine)
    problems = []
    if engine.get("package") != "coqui-tts" or not str(engine.get("version")).startswith("0.28."):
        problems.append("Use the coqui-tts 0.28 Studio environment for training.")
    for name in ("trainer", "TTS.tts.layers.xtts.trainer.gpt_trainer", "torch", "torchaudio",
                 "soundfile", "faster_whisper", "onnxruntime", "huggingface_hub", "speechbrain"):
        try:
            module = importlib.import_module(name)
            print("[OK]", name, getattr(module, "__version__", ""))
            if name == "torch":
                if module.cuda.is_available():
                    print("[CUDA] Auto selection:", memory_profile(module, "auto"))
                else:
                    print("[!] CUDA unavailable. Select CPU (slow) for training.")
        except Exception as exc:
            problems.append(f"{name}: {exc}")
    if not shutil.which("ffmpeg"):
        problems.append("ffmpeg was not found on PATH.")
    if not problems:
        try:
            with tempfile.TemporaryDirectory() as td:
                settings(Path(td), Path(td), argparse.Namespace(
                    epochs=1, batch=1, lr=5e-6))
                print("[OK] GPT training configuration accepted")
        except Exception as exc:
            problems.append(f"Coqui GPT configuration: {exc}")
    if problems:
        raise SystemExit("\n".join("[!] " + issue for issue in problems))
    print("[OK] Imports and device available. Training and model weights not tested.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor")
    prep = sub.add_parser("prepare")
    prep.add_argument("files", nargs="+")
    prep.add_argument("--lang", choices=LANGS, default="fr")
    prep.add_argument("--whisper", default="small")
    prep.add_argument("--root", type=Path, default=LAB/"Corpora")
    check = sub.add_parser("check")
    check.add_argument("manifest")
    job = sub.add_parser("train")
    job.add_argument("manifest")
    job.add_argument("--name", required=True)
    job.add_argument("--runs", type=Path, default=LAB/"Runs")
    job.add_argument("--base")
    job.add_argument("--epochs", type=int, default=3)
    job.add_argument("--batch", type=int, default=1)
    job.add_argument("--accumulate", type=int, default=4)
    job.add_argument("--lr", type=float, default=5e-6)
    job.add_argument("--allow-cpu", action="store_true")
    job.add_argument("--profile", choices=("auto", "low", "full", "cpu"), default="auto",
                     help="Auto: low below 8 GiB free on CUDA. Low and CPU tune the GPT tail only.")
    ab = sub.add_parser("listen")
    ab.add_argument("--model", required=True)
    ab.add_argument("--reference", required=True)
    ab.add_argument("--lang", choices=LANGS, default="fr")
    ab.add_argument("--text", required=True)
    ab.add_argument("--seed", type=int, default=42)
    ab.add_argument("--second-speaker", action="store_true")
    refs = sub.add_parser("references", help="Compare references against a real evaluation clip")
    refs.add_argument("--model", required=True)
    args = p.parse_args(argv)
    if args.action == "doctor":
        return doctor()
    if args.action == "prepare":
        prepare(args.files, args.root, args.lang, args.whisper)
    elif args.action == "check":
        check_corpus(args.manifest)
    elif args.action == "references":
        from voice_reference_test import compare
        compare(args.model)
    elif args.action == "train":
        if args.profile == "cpu":
            # This CLI runs in a separate process. Hide CUDA before importing
            # Torch: Trainer and its data helpers check GPU availability themselves.
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        train(args)
    else:
        audition(args)


if __name__ == "__main__":
    main()

