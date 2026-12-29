"""Paired listening test and Voice Lab routing, without downloaded weights."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.io import wavfile

from studio_voice_lab import VoiceLab
from training_corpus import RATE, write_rows
import voice_reference_test as refs


class ListeningTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = root = Path(temp.name)
        self.trained = root / "export"
        for folder in (self.trained, root / "base"):
            folder.mkdir()
            for name in ("config.json", "model.pth", "vocab.json"):
                (folder / name).write_bytes(b"fixture")
        self.manifest = root / "metadata.tsv"
        (root / "settings.json").write_text(json.dumps({"dataset":str(self.manifest)}))
        self.source = root / "long.wav"
        self.rows, self.parts = [], {}
        self.audio = []
        seconds = np.arange(6*RATE) / RATE
        for i in range(8):
            name = f"clip{i}.wav"
            samples = (4800*np.sin(2*np.pi*(183+i)*seconds)).astype("int16")
            wavfile.write(root / name, RATE, samples)
            self.audio.append(samples)
            self.parts[name] = dict(source=str(self.source), start_s=6*i, end_s=6*i+6)
            self.rows.append(dict(file=name, text=f"Test phrase {i}", split="eval" if i==7 else "train"))
        wavfile.write(self.source, RATE, np.concatenate(self.audio))
        (root/"corpus.json").write_text(json.dumps(dict(language="fr", sources=self.parts)))
        self.save()
        self.enc = Mock()
        self.enc.embed.side_effect = lambda p: np.array([0.,1.]) if Path(p).name=="clip5.wav" else np.array([1.,0.])
        self.enc.cosine.return_value = .6

    def save(self):
        write_rows(self.manifest, self.rows)
        shutil.copyfile(self.manifest, self.run_dir / "reviewed.tsv")

    def test_skip_and_early_eval_never_leak_into_references(self):
        self.rows[0]["split"] = "skip"
        self.rows[2]["split"] = "eval"
        self.save()
        plan = refs._plan(self.trained, self.enc)
        self.assertEqual(Path(plan["reference_ab"]).name, "clip1.wav")
        self.assertEqual(Path(plan["target"]).name, "clip2.wav")
        embedded = {Path(c.args[0]).name for c in self.enc.embed.call_args_list}
        self.assertEqual(embedded, {"clip1.wav","clip3.wav","clip4.wav","clip5.wav","clip6.wav"})
        self.assertIn(Path(plan["reference_cd"]).name, embedded - {"clip1.wav"})
        self.rows[2]["split"] = "train"
        write_rows(self.manifest, self.rows)
        with self.assertRaisesRegex(ValueError, "changed"):
            refs._plan(self.trained, self.enc)

    def test_controlled_grid_and_playback(self):
        calls = []
        def fake_load(folder, device):
            model = Mock()
            model.get_conditioning_latents.side_effect = lambda **kw: kw
            return None, model

        def generate(model, text, lang, latents, path, seed):
            calls.append((text, lang, latents["audio_path"][0], seed))
            samples = self.audio[0] * (len(calls) / 10.)
            wavfile.write(path, 24000, samples.astype("int16"))

        with patch("speaker_identity.SpeakerEncoder", return_value=self.enc), \
                patch.object(refs, "load_local", side_effect=fake_load) as load, \
                patch("xtts_clone.check_engine"), patch("xtts_clone.generate", side_effect=generate):
            folder = refs.compare(self.trained)
        self.assertEqual([c.args[0] for c in load.call_args_list], [self.run_dir/"base", self.trained])
        self.assertEqual(calls, [("Test phrase 7", "fr", str(ref), seed) for ref in
                                (self.source, self.run_dir/"clip6.wav") * 2 for seed in (42, 100)])
        for i in (1, 2):
            data = [refs._read_mono(folder/f"{key}_{i}.wav")[1] for key in "RABCD"]
            levels = [np.sqrt(np.mean(x*x)) for x in data]
            self.assertLess(max(levels)-min(levels), 2e-5)
        self.assertTrue(np.array_equal(wavfile.read(self.run_dir/"clip7.wav")[1], self.audio[7]))
        import tkinter as tk
        root = tk.Tcl()
        lab = VoiceLab.__new__(VoiceLab)
        lab.players = {k:Mock() for k in "RABCD"}
        for name in ("which","use_ref","ui","console"):
            setattr(lab, name, Mock())
        for name in ("pair","listen_note","reference","lang","action"):
            setattr(lab, name, tk.StringVar(root))
        lab.result("REFERENCES_READY: " + str(folder))
        lab.which.current.return_value = 1
        lab.play_pair("D")
        lab.ui.play_file.assert_called_with(str(folder/"D_2.wav"))
        lab.use_alternative()
        self.assertEqual(lab.reference.get(), str(self.run_dir/"clip6.wav"))
        self.assertEqual(lab.action.get(), "Compare models")
        (folder/"A_current_1.wav").touch()
        lab.result("AUDITION_READY: " + str(folder))
        lab.players["R"].configure.assert_called_with(state="disabled")
        self.assertEqual(lab.pair.get(), "1")
        lab.play_pair("A")
        lab.ui.play_file.assert_called_with(str(folder/"A_current_1.wav"))
