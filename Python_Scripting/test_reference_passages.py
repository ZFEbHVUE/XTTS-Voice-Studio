"""Passage selection and pipeline hand-off, with no XTTS model downloads."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

import audio_parameter_search as audio
import reference_passages as rp
import voice_presets
import xtts_optimize
import xtts_pipeline
import xtts_settings


def invoke(module, argv):
    output = io.StringIO()
    with patch.object(sys, "argv", [module.__file__, *argv]), contextlib.redirect_stdout(output):
        module.main()
    return output.getvalue()


def tone(path, seconds, hz=185, volume=.15):
    rate = 16000
    t = np.arange(int(rate * seconds)) / rate
    wavfile.write(path, rate, (32767 * volume * np.sin(2 * np.pi * hz * t)).astype(np.int16))


class PassageTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.source = self.root / "voice with spaces.wav"
        tone(self.source, 45)
        self.current = dict(refs=(str(self.source),), gpt_cond_len=45, max_ref_len=45,
                            gpt_cond_chunk_len=4)

    def test_short_silent_and_multiple_references_do_not_render(self):
        def stop(*args):
            self.fail("unexpected generation")
        for seconds, level in [(11.9, .1), (12, 0), (40, 0)]:
            tone(self.source, seconds, volume=level)
            current, report = rp.compare_passages(self.current, ["A", "B"], [0, 42, 75],
                                                  self.root, stop)
            self.assertIs(current, self.current)
            self.assertEqual(report["status"], "skipped")
        for cond, texts, seeds in [(dict(self.current, refs=("a", "b")), ["A", "B"], [1,2,3]),
                                  (self.current, ["A", "A"], [1,2,3]),
                                  (self.current, ["A", "B"], [1,1,3])]:
            self.assertFalse(rp.compare_passages(cond, texts, seeds, self.root, stop)[1]["adopted"])

    def test_two_disjoint_regions_at_minimum_duration(self):
        tone(self.source, 12)
        items = rp.make_passages(self.source, self.root)
        self.assertEqual([(i["start_s"], i["end_s"]) for i in items], [(0, 6), (6, 12)])

    def test_unstable_identity_or_damaged_words_rejected(self):
        def rows(scores, identity=.75, accent=.9, wer=0):
            return [dict(details=[dict(score=s, identity=identity, accent=accent, wer=wer)
                                  for s in pair]) for pair in scores]
        base = rows([(.7, .7)] * 3)
        high = [(.8, .8)] * 3
        for challenger in [rows(high), rows(high, .82, .7), rows(high, .82, wer=.1),
                           rows([(.65, .9)] * 3, .82),
                           rows([(.95, .95), (.68, .68), (.68, .68)], .82)]:
            self.assertTrue(rp._review(base, challenger)["rejected_because"])
        self.assertFalse(rp._review(base, rows(high, .82))["rejected_because"])

    def run_pipeline(self, winner, damage=False):
        target = self.source
        measured, commands, metadata = [], [], {}
        xb = xtts_settings.format_block(dict(seed=0, gpt_cond_len=45, max_ref_len=45))
        ab = "[1, FR, 1, -5, 5.5, 6.5, -0.9, 101, 0, 0, 0, 0, 0, 0, 0, 1]"
        def generate(model, text, lang, paths, path, **kwargs):
            names = tuple(Path(p).name for p in paths)
            good = names == winner
            metadata[path] = good
            tone(path, .15, hz=250 if good else 150, volume=.32 if good else .11)
        class Pron:
            def __init__(self, **kwargs): pass
            def score(self, path, **kwargs):
                return {"score": .92, "wer": .25 if damage and metadata[path] else 0.}
        class Encoder:
            def __init__(self, **kwargs): pass
            def embed(self, path):
                if path not in metadata:
                    measured.append(path)
                return np.array([.89 if metadata.get(path) else .68])
            def cosine(self, a, b):
                return b[0]
        mocks = {"torch": types.SimpleNamespace(),
                 "xtts_clone": types.SimpleNamespace(load_xtts=lambda d: (None, None),
                    compute_latents=lambda model,p,**kw: [p] if isinstance(p,str) else p,
                    generate=generate),
                 "pron_score": types.SimpleNamespace(PronScorer=Pron),
                 "speaker_identity": types.SimpleNamespace(SpeakerEncoder=Encoder)}
        result = {}
        def run(cmd, tag):
            commands.append(cmd)
            if "voice_analyser.py" in cmd[1]:
                return 0, xb + "\n" + ab
            if "xtts_optimize.py" in cmd[1]:
                self.assertIn("--compare-passages", cmd)
                log = invoke(xtts_optimize, cmd[2:])
                result.update(json.loads(Path(cmd[cmd.index("--result-json")+1]).read_text()))
                return 0, log
            self.assertEqual(cmd[2], str(target))
            refs = cmd[cmd.index("--clone-refs")+1:cmd.index("--xtts-block")]
            self.assertEqual(refs, result["selected_refs"])
            self.assertTrue(all(Path(r).is_file() for r in refs))
            return 0, "Next []    : " + ab
        original = self.source.read_bytes()
        with patch.dict(sys.modules, mocks), patch.object(xtts_pipeline, "run_stream", run), \
                patch.object(voice_presets, "PRESET_DIR", str(self.root / "presets")):
            log = invoke(xtts_pipeline, ["--voice", str(target), "FR", "--no-curate", "--device",
                         "cpu", "--compare-passages", "--max-ref-len", "45",
                         "--seeds", "0 42 100", "--cond-budget", "1",
                         "--budget", "6", "--preset-name", "example", "--objective", "identity"])
            self.assertIn("Audio search off", log)
            self.assertNotIn("information skipped", log)
            self.assertEqual(voice_presets.get("example")["references"], result["selected_refs"])
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(measured, [str(target)])
        self.assertEqual(result["generations"], dict(conditioning=1, passages=30, sampling=6, holdout=2))
        comparison = result["passage_comparison"]
        self.assertFalse(set(comparison["search_texts"]).intersection(result["holdout_texts"]))
        folder = Path(comparison["directory"])
        self.assertEqual(json.loads((folder/"comparison.json").read_text()), comparison)
        for label in ("A_current", "B_alternative"):
            recipe = comparison["auditions"][label]
            self.assertTrue(all(Path(r).exists() for r in recipe["references"]))
            params = xtts_settings.parse_block(recipe["xtts_block"])
            self.assertEqual(params["seed"], comparison["audition_seed"])
            self.assertEqual(params["trim_end"], 0)
            if label == "A_current":
                self.assertEqual(recipe["references"], [str(target)])
            else:
                self.assertEqual(tuple(Path(p).name for p in recipe["references"]), winner)
                self.assertEqual(params["gpt_cond_len"], 12*len(winner))
        for i in (1, 2):
            levels = [np.std(wavfile.read(folder / f"{label}_{i}.wav")[1].astype(float))
                      for label in ("A_current", "B_alternative")]
            self.assertLess(abs(20*np.log10(levels[0]/levels[1])), .01)
        return comparison, xtts_settings.parse_block(result["xtts_block"])

    def test_middle_or_combined_passages_survive_cleanup_and_preset_reload(self):
        for names in [("passage_2.wav",), ("passage_1.wav", "passage_2.wav", "passage_3.wav")]:
            with self.subTest(winner=names):
                report, params = self.run_pipeline(names)
                self.assertTrue(report["adopted"])
                self.assertEqual(tuple(Path(x).name for x in report["selected_refs"]), names)
                self.assertEqual(params["gpt_cond_len"], 12*len(names))

    def test_worse_word_error_rate_keeps_original_and_audition(self):
        report, params = self.run_pipeline(("passage_2.wav",), damage=True)
        self.assertFalse(report["adopted"])
        self.assertEqual(report["selected_refs"], [str(self.source)])
        self.assertEqual(params["gpt_cond_len"], 45)

    def test_zero_review_distinguishes_scored_failed_held_and_unknown(self):
        lines = audio.zero_review(dict(final_block={"lp":0, "NR":0, "comp":0, "pan":0, "reverb":.1},
                    held={"pan":"editorial"}, field_trials={
                        "NR":[dict(value=.3,status="failed")],
                        "lp":[dict(value=6000,status="scored"),dict(value=0,status="scored")]}))
        self.assertIn("nonzero values scored: 6000", lines[0])
        self.assertIn("failed: 0.3", lines[1])
        self.assertIn("no scored", lines[2])
        self.assertIn("held: editorial", lines[3])
        self.assertEqual(len(lines), 4)


if __name__ == "__main__":
    unittest.main()
