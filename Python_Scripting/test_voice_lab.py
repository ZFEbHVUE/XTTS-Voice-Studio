"""Offline checks for the voice lab, ranking and XTTS model hand-off."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

import numpy as np
from scipy.io import wavfile

import studio_model
import training_corpus as corpus
import voice_expression as expr
from voice_fidelity import paired_decision
from voice_takes import VoiceTakeSelector
import voice_presets
import xtts_settings
import xtts_train
import xtts_clone


def signal(f0=195, span=2., rate=4., gap=0., seconds=4.5):
    t = np.arange(round(seconds*16000))/16000
    f = f0 * 2**(span*np.sin(2*np.pi*.7*t)/12.)
    x = .22*np.sin(2*np.pi*np.cumsum(f)/16000) * (.52+.48*np.cos(2*np.pi*rate*t))
    x[(t >= 2) & (t < 2+gap)] = 0.
    return x.astype(np.float32)


class ExpressionTests(unittest.TestCase):
    def test_pitch_range_rhythm_and_internal_pause(self):
        target = expr.prosody(signal())
        self.assertAlmostEqual(target['pitch_hz'], 195, delta=4)
        self.assertGreater(target['span_st'], 3.)
        self.assertAlmostEqual(target['pulses_s'], 4., delta=.4)
        self.assertAlmostEqual(expr.compare_prosody(target, target)[0], 1.)
        flat = expr.prosody(signal(span=.1))
        self.assertLess(flat["span_st"], .5)
        faster = expr.prosody(signal(rate=6))
        self.assertGreater(faster["pulses_s"], target["pulses_s"]+1)
        paused = expr.prosody(signal(gap=.7))
        self.assertGreater(paused["gap_fraction"], .12)
        for changed in (flat, faster, paused, expr.prosody(signal(f0=250))):
            self.assertLess(expr.compare_prosody(target, changed)[0], .99)
        with self.assertRaises(ValueError):
            expr.prosody(np.zeros(8000))

    def test_breath_proxy_only_for_quiet_noisy_internal_gap(self):
        x = signal(gap=.55)
        self.assertEqual(expr.prosody(x)["breath_proxy"], 0.)
        x[32000:40800] = np.random.default_rng(42).normal(0, .006, 8800)
        self.assertGreater(expr.prosody(x)["breath_proxy"], .07)
        self.assertLess(expr.prosody(np.pad(signal(), (12000,12000)))["gap_fraction"], .02)

    def test_real_wavs_and_independent_encoder_have_separate_votes(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td)/"test.wav"
            wavfile.write(a, 16000, signal())
            encoder = Mock()
            encoder.embed.side_effect = [np.array([1.,0.]),np.array([1.,0.]),np.array([0.,1.])]
            judge = expr.ExpressionJudge([a], True, True, encoder)
            match = judge.evaluate(a)
            other = judge.measure(signal(f0=120,rate=6))
            self.assertAlmostEqual(match["acoustic"],1.)
            self.assertAlmostEqual(match["wespeaker"],1.)
            self.assertAlmostEqual(other["wespeaker"],0.)
            self.assertGreater(expr.rank(.73, match),expr.rank(.75,other))
            json.dumps([match,other],allow_nan=False)

    def test_fidelity_rejects_losing_second_speaker_match(self):
        def row(i):
            base = dict(score=.6, identity=.72, clipped_fraction=0.,
                        expression=dict(wespeaker=.81))
            heard = dict(score=.89, wer=0, text="word", detected="en")
            return dict(text=str(i), base_metrics=base,
                        candidate_metrics=dict(base, score=.78, expression=dict(wespeaker=.62)),
                        base_asr=heard, candidate_asr=heard)
        answer = paired_decision([row(i) for i in range(3)])
        self.assertFalse(answer["adopted"])
        self.assertIn("WeSpeaker", str(answer["reasons"]))

    def test_expression_can_win_an_ecapa_tie_but_not_bad_words(self):
        def take(r,wer=0):
            return .72, dict(text="word", detected="en", score=.87, wer=wer, expression={},
                             voice_rank=r)
        judge = NS(encoder=None)
        with patch.dict(os.environ, {"XTTS_STUDIO_PROSODY":"1"}), \
             patch("voice_expression.ExpressionJudge",return_value=judge):
            picker = VoiceTakeSelector(3)
            with patch.object(picker,"_ready"),patch.object(picker,"_target"), \
                 patch.object(picker,"_measure",side_effect=[take(.56),take(.68),take(.92,.5)]):
                self.assertEqual(picker.choose(lambda seed:seed, (), "word", "en", 0), 1)


    def test_optimizer_can_choose_a_better_phrase_over_a_small_ecapa_advantage(self):
        import xtts_optimize
        with tempfile.TemporaryDirectory() as td:
            ref, result = Path(td)/"ref.wav",Path(td)/"winner.json"
            wavfile.write(ref,16000,signal())
            metadata = {}
            def generate(model, text, lang, latents, path, **params):
                good = params["seed"] == 42
                metadata[path] = good
                wavfile.write(path,16000,signal(f0=195 if good else 250, seconds=2.5))
            class Encoder:
                def __init__(self, **kw): pass
                def embed(self, path): return np.array([.70 if metadata.get(path) else .71])
                def cosine(self, a, b): return b[0]
            fake = {"torch":NS(), "xtts_clone":NS(load_xtts=lambda dev:(None,None),
                compute_latents=lambda *a,**kw:None, generate=generate),
                "speaker_identity":NS(SpeakerEncoder=Encoder),
                "pron_score":NS(PronScorer=lambda **kw:NS(score=lambda *a,**kw:
                    dict(score=.96, text="word",wer=0,detected="fr")))}
            model = NS(embed=lambda x:np.array([1.,0.]))
            def run(args):
                argv = ["xtts_optimize.py",str(ref),"FR","--seeds","0 42","--device","cpu",
                        "--method","coord","--rounds","0","--no-search-conditioning",
                        "--objective","identity","--budget","4","--result-json",str(result),
                        "--xtts-block",xtts_settings.format_block(dict(seed=0)), *args]
                with patch.dict(sys.modules, fake),patch.object(sys,"argv",argv), \
                     patch.object(expr,"WeSpeaker",return_value=model),contextlib.redirect_stdout(io.StringIO()):
                    xtts_optimize.main()
                return json.loads(result.read_text())
            vanilla = run([])
            enhanced = run(["--prosody","--second-speaker"])
            self.assertEqual(xtts_settings.parse_block(vanilla["xtts_block"])["seed"],0)
            self.assertEqual(xtts_settings.parse_block(enhanced["xtts_block"])["seed"],42)
            self.assertEqual(enhanced["expression"]["source"],"holdout")
            self.assertAlmostEqual(enhanced["expression"]["measurements"][0]["wespeaker"],1.)


class LabFiles(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.folder = Path(td.name)

    def make_data(self):
        inputs = []
        for i in range(6):
            file = self.folder/f"sample {i}.wav"
            wavfile.write(file,16000,signal(f0=170+i*5))
            file.with_suffix(".txt").write_text(f"This is a take number {i}.")
            inputs.append(file)
        return corpus.prepare(inputs, self.folder, language="en")

    @unittest.skipUnless(shutil.which("ffmpeg"),"ffmpeg required")
    def test_pre_cut_audio_resamples_and_rejects_duplicate_validation(self):
        manifest = self.make_data()
        groups, stats = corpus.check_corpus(manifest)
        self.assertEqual(stats["clips"],dict(train=5, eval=1))
        self.assertEqual(groups["eval"][0]["language"],"en")
        rows = corpus.read_rows(manifest)
        rows[-1]["text"] = rows[0]["text"].upper()
        corpus.write_rows(manifest, rows)
        with self.assertRaisesRegex(ValueError, "identical transcript"):
            corpus.check_corpus(manifest)
        rows[-1]["text"] = "Different words"
        rows[-1]["file"] = rows[0]["file"]
        corpus.write_rows(manifest, rows)
        with self.assertRaisesRegex(ValueError,"duplicate recording"):
            corpus.check_corpus(manifest)
        rows[-1]["file"] = "../sample 0.wav"
        corpus.write_rows(manifest, rows)
        with self.assertRaisesRegex(ValueError,"inside this corpus"):
            corpus.check_corpus(manifest)

    def test_word_windows_do_not_copy_audio_across_splits(self):
        words = [(i*.50, i*.50+.41, f" item{i}") for i in range(60)]
        parts = list(corpus._windows(words,30))
        self.assertGreaterEqual(len(parts), 3)
        self.assertEqual(" ".join(c[2] for c in parts)," ".join(f"item{i}" for i in range(60)))
        for n,(a,b,_) in enumerate(parts):
            self.assertTrue(3.05 <= b-a <= 11)
            if n:
                self.assertGreaterEqual(a,parts[n-1][1])

    def test_preset_keeps_selected_model_and_missing_model_is_explicit(self):
        name = str(self.folder / "trained model")
        with patch.object(voice_presets,"PRESET_DIR",str(self.folder)):
            voice_presets.save("speaker",xtts_settings.format_block({}),"[1, FR, 1]",model_dir=name)
            self.assertEqual(voice_presets.get("speaker")["model_dir"],name)
        with self.assertRaises(FileNotFoundError):
            studio_model.verify(name)

    def test_xtts_load_uses_selected_bundle(self):
        with patch.dict(os.environ,{"XTTS_STUDIO_MODEL":str(self.folder)}), \
             patch.dict(sys.modules,{"torch": NS()}), patch.object(xtts_clone,"check_engine"), \
             patch.object(studio_model,"load_local",return_value=("api","weights")) as loader:
            self.assertEqual(xtts_clone.load_xtts("cpu"), ("api","weights"))
            loader.assert_called_once_with(str(self.folder),"cpu")


    @unittest.skipUnless(shutil.which("ffmpeg"),"ffmpeg required")
    def test_long_recording_with_word_times_creates_reviewable_corpus(self):
        path = self.folder/"one voice.wav"
        wavfile.write(path,16000,signal(seconds=45))
        words = [NS(word=f" item{i}"+("." if i%10==9 else ""),
                    start=i*.5,end=i*.5+.43) for i in range(90)]
        asr = NS(transcribe=Mock(return_value=([NS(words=words)],None)))
        with patch.dict(sys.modules,{"faster_whisper": NS(WhisperModel=lambda *a,**kw:asr)}):
            manifest = corpus.prepare([path], self.folder)
        groups, stats = corpus.check_corpus(manifest)
        self.assertEqual(len(groups["train"]),8)
        self.assertEqual(len(groups["eval"]),1)
        self.assertEqual(len(asr.transcribe.call_args.args[0]), 45*16000)
        self.assertEqual(stats["language"],"fr")

    @unittest.skipUnless(shutil.which("ffmpeg"),"ffmpeg required")
    def test_training_job_isolated_export_and_strict_reload_failure(self):
        from contextlib import ExitStack
        manifest = self.make_data()
        base = self.folder/"base weights"
        base.mkdir()
        for filename in xtts_train.TRAIN_FILES:
            (base/filename).write_bytes(b" "*200)
        (base/"config.json").write_text(json.dumps({"model":"xtts","notes":" "*200}))
        recorded = []
        class Tensor:
            requires_grad = True
            def __init__(self, value): self.value = np.array([value], float)
            def detach(self): return self
            def reshape(self,*shape): return self
            def __getitem__(self,s): return self
            def float(self): return self
            def cpu(self): return self
            def clone(self): return Tensor(self.value[0])
        def model(config):
            weight = Tensor(0.)
            recorded.append(config)
            core = NS(gpt=NS(named_parameters=lambda:[("w",weight)]),
                      tokenizer=NS(encode=lambda text,lang:[3,17,52]),
                      state_dict=lambda:{"gpt.w":weight})
            return NS(xtts=core)
        class Trainer:
            def __init__(self, args, config, **kw):
                recorded.append((args,kw))
                self.weight = kw["model"].xtts.state_dict()["gpt.w"]
            def fit(self):
                self.weight.value[0] += .1
        modules = {"trainer": NS(Trainer=Trainer,TrainerArgs=NS),
                   "TTS.tts.layers.xtts.trainer.gpt_trainer":NS(
                      GPTTrainer=model,GPTArgs=NS,GPTTrainerConfig=NS),
                   "TTS.tts.configs.xtts_config": NS(XttsAudioConfig=NS),
                   "torch":NS(cuda=NS(is_available=lambda:False),isfinite=lambda x:np.isfinite(x.value),
                              equal=lambda a,b:np.array_equal(a.value,b.value),
                              save=lambda state,path:Path(path).write_bytes(b"test tensors"))}
        runs = self.folder / "runs"
        options = ["train", str(manifest), "--base",str(base),"--name","test",
                   "--epochs","1","--runs",str(runs),"--allow-cpu"]
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules,modules))
            stack.enter_context(patch.object(xtts_train.shutil,"disk_usage",return_value=NS(free=2**40)))
            stack.enter_context(patch.object(xtts_clone,"check_engine",return_value={
                "package":"coqui-tts","version":"0.28.0"}))
            loader = stack.enter_context(patch.object(xtts_train,"load_local",
                side_effect=[RuntimeError("incompatible shapes"),(None,None)]))
            with self.assertRaisesRegex(RuntimeError, "incompatible shapes"):
                xtts_train.main(options)
            self.assertFalse(list(runs.glob("*/export/studio_model.json")))
            xtts_train.main(options)
            self.assertEqual(len(list(runs.glob("*/export/studio_model.json"))), 1)
            self.assertEqual(len(list(runs.iterdir())), 2)
            self.assertEqual(loader.call_count, 2)
            self.assertNotEqual(base/"model.pth",Path(recorded[0].model_args.xtts_checkpoint))
            self.assertEqual(recorded[0].audio.output_sample_rate, 24000)
            self.assertEqual(recorded[1][0].grad_accum_steps,4)
            self.assertEqual(len(recorded[1][1]["train_samples"]),5)
            self.assertEqual(len(recorded[1][1]["eval_samples"]),1)

    def test_lab_model_selector_and_project_roundtrip(self):
        import studio_voice_lab as lab
        import tkinter as tk
        root = tk.Tcl()
        selector = lab.VoiceLab.__new__(lab.VoiceLab)
        selector.model = tk.StringVar(root)
        selector.prosody = tk.BooleanVar(root)
        selector.second = tk.BooleanVar(root)
        selector.registry,selector.combo = {},Mock()
        folder = self.folder / "Trained voice"
        folder.mkdir()
        for name in studio_model.FILES:
            (folder/name).write_bytes(b"test")
        with patch.object(lab,"models",return_value=[("voice",folder)]):
            selector.select(folder)
            selector.prosody.set(True)
            selector.second.set(True)
            cfg = {k.strip():v.strip() for k,v in (l.split("=",1)
                for l in selector.project_options().splitlines())}
            selector.select("")
            selector.prosody.set(False)
            selector.restore(cfg)
            self.assertEqual(selector.environment(),dict(XTTS_STUDIO_MODEL=str(folder),
                XTTS_STUDIO_PROSODY="1",XTTS_STUDIO_SECOND="1"))
            (folder/"model.pth").unlink()
            with self.assertRaises(FileNotFoundError):
                selector.restore(cfg)


if __name__ == "__main__":
    unittest.main()

