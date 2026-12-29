"""Memory-profile and reviewed-corpus regression checks. No external weights."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from studio_voice_lab import VoiceLab
import xtts_train as train


class VoiceMemory(unittest.TestCase):
    def test_device_policy(self):
        torch = NS(cuda=Mock())
        torch.cuda.is_available.return_value = True
        torch.cuda.get_device_name.return_value = "test"
        torch.cuda.mem_get_info.return_value = (3*train.GIB, int(3.63*train.GIB))
        self.assertEqual(train.memory_profile(torch, "auto"), "low")
        self.assertEqual(train.memory_profile(torch, "full"), "full")
        torch.cuda.mem_get_info.return_value = (10*train.GIB, 12*train.GIB)
        self.assertEqual(train.memory_profile(torch, "auto"), "full")
        self.assertEqual(train.memory_profile(torch, "low"), "low")
        torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "CPU"):
            train.memory_profile(torch, "low")
        self.assertEqual(train.memory_profile(torch, "cpu"), "cpu")

    def test_load_existing_reviewed_corpus_and_submit(self):
        import tkinter as tk
        root = tk.Tcl()
        lab = VoiceLab.__new__(VoiceLab)
        lab.ui, lab.tree, lab.console = Mock(), Mock(), Mock()
        lab.ui.SCRIPTS_DIR = "Python_Scripting"
        lab.tree.selection.return_value = ()
        lab.tree.get_children.return_value = ()
        for key, value in dict(lang="en", action="Prepare clips", name="Test", epochs="1",
                               batch="1", accum="4", lr="5e-6", profile="Low VRAM", base="",
                               manifest="", stats="").items():
            setattr(lab, key, tk.StringVar(root, value=value))
        lab.reviewed = tk.BooleanVar(root, value=True)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"metadata.tsv"
            original = "split\tfile\ttext\ntrain\twavs/clip.wav\tCorrected words.\n"
            path.write_text(original, encoding="utf-8")
            (path.parent/"corpus.json").write_text(json.dumps({"language":"fr"}))
            lab.manifest.set(str(path))
            lab.open_corpus()
            self.assertEqual(lab.lang.get(), "fr")
            self.assertEqual(lab.action.get(), "Check corpus")
            self.assertFalse(lab.reviewed.get())
            lab.action.set("Train GPT")
            lab.run(None)
            lab.ui.run_cmd.assert_not_called()
            lab.reviewed.set(True)
            lab.run(None)
            command = lab.ui.run_cmd.call_args.args[0]
            self.assertEqual(command[2:4], ["train", str(path.resolve())])
            self.assertEqual(command[command.index("--profile")+1], "low")
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_gradients_do_not_reach_frozen_weights(self):
        try:
            import torch
            from torch import nn
        except ImportError:
            self.skipTest("PyTorch unavailable")
        model = nn.Module()
        model.xtts = nn.Module()
        model.xtts.gpt = gpt = nn.Module()
        model.xtts.hifigan_decoder = nn.Linear(4,4)
        gpt.gpt = nn.Module()
        gpt.gpt.config = NS(use_cache=True)
        gpt.gpt.h = nn.ModuleList([nn.Linear(4,4), nn.Linear(4,4)])
        gpt.gpt.ln_f = nn.LayerNorm(4)
        gpt.final_norm = nn.LayerNorm(4)
        gpt.mel_head = nn.Linear(4,3)
        gpt.text_head = nn.Linear(4,2)
        train.train_tail(model)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-6)
        before = {k:v.detach().clone() for k,v in model.named_parameters()}
        x = gpt.gpt.h[0](torch.ones(2,4))
        self.assertFalse(x.requires_grad)
        x = gpt.final_norm(gpt.gpt.ln_f(gpt.gpt.h[1](x)))
        (gpt.mel_head(x).sum() + gpt.text_head(x).sum()).backward()
        opt.step()
        changed = {k for k,p in model.named_parameters() if not torch.equal(p, before[k])}
        self.assertIn("xtts.gpt.mel_head.bias", changed)
        self.assertIn("xtts.gpt.gpt.h.1.weight", changed)
        for k,p in model.named_parameters():
            if not p.requires_grad:
                self.assertIsNone(p.grad)
                self.assertNotIn(k, changed)
                self.assertNotIn(p, opt.state)


if __name__ == "__main__":
    unittest.main()
