"""Run with python -m unittest test_prosody_match. No GPU, models or recordings required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
from scipy import signal
import soundfile as sf

import prosody_match as pm


RATE = 16000


def voice(pitch, gap, scale=1.):
    """Two voiced phrases with fixed vowel resonances and different glides."""
    t = np.arange(int(.72*RATE))/RATE
    parts = []
    for factor, formants in ((1., [610, 1450, 2770]), (-1., [435, 2050, 3050])):
        f = pitch*2**(scale*factor*(t-.36)*5/12.)
        phase = np.cumsum(f/RATE)
        pulses = np.diff(np.floor(phase), prepend=0.)
        x = sum(signal.lfilter(*signal.iirpeak(hz, hz/135., fs=RATE), pulses) for hz in formants)
        parts.append(.55*x/max(abs(x))*signal.windows.tukey(len(t),.1))
    return np.concatenate([parts[0], np.zeros(round(gap*RATE)), parts[1]])


class ProsodyTests(unittest.TestCase):
    def setUp(self):
        self.ref = voice(168,.19,1.3)
        self.take = voice(199,.38)
        self.profile = pm.Analysis(self.ref,RATE)

    def test_pitch_and_formants_with_pause_lock(self):
        corrected, r = pm.match(self.take, RATE, self.profile, pauses=False)
        self.assertEqual(len(corrected), len(self.take))
        self.assertTrue(np.all(np.isfinite(corrected)))
        self.assertLess(max(abs(corrected)),1.)
        self.assertLess(abs(r['after']['median_hz']-168),5)
        self.assertLess(r['selected_cost'],r['original_cost'])
        self.assertEqual(len(r['after']['f1_f2_f3_hz']),3)
        self.assertLess(max(abs(np.array(r['formant_drift_hz'])/r['before']['f1_f2_f3_hz'])), .18)
        self.assertEqual(r['pause_edits'],[])

    def test_protect_speech_and_long_script_pauses(self):
        x = voice(168,.51)
        y, edits = pm._edit_pauses(x, RATE, pm._quiet(x,RATE), self.profile, {0:0}, True, 1)
        self.assertEqual(len(edits),1)
        self.assertLess(len(y),len(x))
        np.testing.assert_array_equal(y[:11000],x[:11000])
        np.testing.assert_array_equal(y[-11000:],x[-11000:])
        self.assertEqual(pm._quiet(voice(168,3.),RATE),[])

    def test_disabled_and_invalid_inputs(self):
        x, r = pm.match(self.take, RATE, self.profile, strength=0.)
        np.testing.assert_array_equal(x,self.take)
        self.assertFalse(r['pause_edits'])
        with self.assertRaises(ValueError):
            pm.match(np.zeros(RATE),RATE,self.profile)
        with self.assertRaisesRegex(ValueError, "stereo mix"):
            pm.match(np.stack([x,x[::-1]],axis=1), RATE, self.profile)

    def test_pipeline_slice_and_safe_output(self):
        import xtts_pipeline
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            target = Path(d)/"real.wav"
            sf.write(target,np.r_[np.zeros(RATE), self.ref],RATE)
            take = Path(d)/"take.wav"
            sf.write(take,self.take,RATE)
            original = take.read_bytes()
            previous = Path(d)/"take_prosody.wav"
            previous.write_bytes(b"keep")
            job = dict(clone=str(take), target=str(target), references=[], 
                       fit=dict(interval=[1.,1.+len(self.ref)/RATE]))
            xtts_pipeline._match_output(job)
            new = Path(job['prosody_file'])
            r = json.loads(new.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertTrue(new.is_file())
            self.assertEqual(sf.info(new).samplerate, RATE)
            self.assertEqual(r['mode'], 'same words')
            self.assertLess(abs(r['after']['pauses_ms'][0]-r['reference']['pauses_ms'][0]),35)
            self.assertEqual(previous.read_bytes(),b"keep")
            self.assertEqual(take.read_bytes(),original)

    def test_generator_panned_mono(self):
        from pydub import AudioSegment
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            target = Path(d)/"real.wav"
            sf.write(target,self.ref,RATE)
            stereo = np.column_stack([self.take, self.take*.5])
            take = AudioSegment((stereo*32767).astype('<i2').tobytes(),
                                frame_rate=RATE,sample_width=2,channels=2)
            result = pm.match_segment(take,((str(target),target.stat().st_mtime_ns,target.stat().st_size),))
            self.assertEqual(result.channels, 2)
            self.assertEqual(len(result),len(take))        # script pauses are left alone
            samples = np.array(result.get_array_of_samples(),float).reshape(-1,2)
            np.testing.assert_allclose(samples[:,1],samples[:,0]*.5,atol=2.)
            self.assertLess(abs(pm.Analysis(samples/32768.,RATE).summary()["median_hz"]-168),5)


    def test_voice_lab_pair_workflow(self):
        import os
        import re
        import sys
        from test_clonage_regressions import FakeVar, FakeWidget, extract_functions
        with tempfile.TemporaryDirectory() as d:
            take, real = Path(d)/"B_2.wav", Path(d)/"R_2.wav"
            take.touch()
            real.touch()
            played, commands, actions = [], [], {}
            tk = types.SimpleNamespace(**{key:FakeWidget for key in
                ("Button","Frame","Entry","Checkbutton","Combobox","Label","LabelFrame")},
                BooleanVar=FakeVar, StringVar=FakeVar)
            ns = dict(tk=tk, ttk=tk, re=re, os=os, sys=sys, SCRIPTS_DIR=d,
                      DIR_VOICES=d, DIR_OUTPUT=d, DIR_PROMPTS=d, play_file=played.append,
                      filedialog=types.SimpleNamespace(askopenfilename=lambda **kw:str(take)),
                      scrollable_tab=lambda *a:(FakeWidget(),FakeWidget()),add_console=lambda *a:None,
                      add_row=lambda *a, **kw:None,log=lambda *a:None,
                      make_btn=lambda f,t,fn,i:actions.update({t:fn}),
                      run_cmd=lambda cmd,*a,**kw: commands.append((cmd,kw["line_callback"])))
            extract_functions("xtts_studio.py", {"tab_pitch"}, ns)
            ns["tab_pitch"](None)
            buttons = FakeWidget.buttons
            buttons["Open Voice Lab pair..."]()
            actions[">  Match prosody"](None)
            cmd, finished = commands[0]
            self.assertEqual(cmd[2:4], [str(take),str(real)])
            self.assertIn("--same-words", cmd)
            self.assertNotIn("--keep-pauses",cmd)
            after = Path(d)/"B_2_prosody.wav"
            after.touch()
            finished("PROSODY_READY: "+str(after))
            for key in ["Reference","Before","After"]:
                buttons[key]()
            self.assertEqual(played,list(map(str,(real,take,after))))


if __name__ == "__main__":
    unittest.main()
