"""3.11.1: ChatGPT's cloning fix, completed.

The voice "Mo" was cloned from speaker_1.wav, the 10 s listening sample of
Who speaks?, curated to 8.9 s. Now: the samples are called speaker_N_listen.wav,
curation, pipeline and generator warn about a listening sample or less than
15 s of reference, and the generator checks the voices of a script before it
loads the model.

    python -m unittest test_3111_cloning_fix -v
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy.fft  # noqa: E402,F401
import soundfile as sf  # noqa: E402

import reference_checks as RC  # noqa: E402
import test_3106_multi_clip_voice as T3106  # noqa: E402
from test_3106_multi_clip_voice import tone  # noqa: E402


class ReferenceCheckTests(unittest.TestCase):
    def test_listening_samples_are_recognised(self):
        self.assertTrue(RC.listening_sample('/x/vendredi_speakers/speaker_1.wav'))
        self.assertTrue(RC.listening_sample('/x/vendredi_speakers/speaker_1_curated.wav'))
        self.assertTrue(RC.listening_sample('/anywhere/speaker_2_listen.wav'))
        self.assertTrue(RC.listening_sample('/x/Voices/speaker_3_listen_curated.wav'))
        self.assertFalse(RC.listening_sample('/x/Voices_Cloning/speaker_1.wav'))
        self.assertFalse(RC.listening_sample('/x/vendredi_speakers/elle.wav'))

    def test_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, 'vendredi_speakers')
            folder.mkdir()
            sample = tone(folder / 'speaker_1_curated.wav', 9, 200)
            notes = RC.reference_notes(sample)
            self.assertEqual(len(notes), 2)
            self.assertIn('listening sample', notes[0])
            self.assertIn('Only 9.0 s', notes[1])
            long = tone(Path(tmp, 'elle.wav'), 20, 200)
            self.assertEqual(RC.reference_notes([long]), [])
            self.assertEqual(RC.reference_notes([long, tone(Path(tmp, 'b.wav'), 4, 300)]), [])
            self.assertIn('Only 12.0 s', RC.reference_notes([long], total=12.)[0])
            self.assertEqual(RC.reference_notes([str(Path(tmp, 'missing.wav'))]), [])


class CurationNoteTests(unittest.TestCase):
    def run_curate(self, *argv):
        import curate_reference as CR
        out = io.StringIO()
        with patch.object(CR, 'curate', return_value=None), \
                patch.object(sys, 'argv', ['curate_reference.py', *argv]), contextlib.redirect_stdout(out):
            CR.main()
        return out.getvalue()

    def test_curation_warns_unless_the_pipeline_asks_it_not_to(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, 'show_speakers')
            folder.mkdir()
            sample = tone(folder / 'speaker_1_listen.wav', 10, 200)
            out = self.run_curate(sample, '-o', str(Path(tmp, 'c.wav')))
            self.assertIn('[!] speaker_1_listen.wav: a Who speaks? listening sample', out)
            self.assertIn('[!] Only 10.0 s of reference audio', out)
            quiet = self.run_curate(sample, '-o', str(Path(tmp, 'c.wav')), '--no-reference-notes')
            self.assertNotIn('[!]', quiet)


class PipelineNoteTests(unittest.TestCase):
    """Runs the pipeline with the stand-in tools of test_3106 (curation keeps 5 s)."""
    def setUp(self):
        self.p = T3106.PipelineTests('test_clips_are_curated_together_and_handed_to_xtts_separately')
        self.p.setUp()
        self.addCleanup(self.p.doCleanups)

    def test_listening_sample_and_short_curation_are_reported(self):
        folder = self.p.dir / 'vendredi_speakers'
        folder.mkdir()
        sample = tone(folder / 'speaker_1_listen.wav', 10, 200)
        out = self.p.run_pipeline('--voice', sample, 'FR')
        self.assertIn('[!] speaker_1_listen.wav: a Who speaks? listening sample', out)
        self.assertIn('[!] Only 10.0 s of reference audio', out)
        self.assertIn('[!] After curation: Only 5.0 s', out)
        self.assertIn('--no-reference-notes', self.p.tool('curate_reference.py'))

    def test_a_long_voice_is_not_reported(self):
        out = self.p.run_pipeline('--voice', tone(self.p.dir / 'elle.wav', 30, 200), 'FR')
        self.assertNotIn('listening sample', out)
        self.assertNotIn('Only ', out.replace('After curation: Only 5.0 s', ''))


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import guided_meditation_generator_v23 as G
        cls.G = G

    def test_voice_numbers_of_a_script(self):
        G = self.G
        script = ('{1, 42}\n[1, FR, 0.9]\nBonjour.\n[pause=2s]\n{2, 7}\n[2, FR]\nSalut.\n'
                  '[music=1]\n[parallel offset=1]\n[3, FR]\nEnsemble.\n[/parallel]\n{0, 5}\n')
        self.assertEqual(G.script_voice_numbers(G.script_segments(script)), {1, 2, 3})

    def test_a_voice_without_references_stops_before_the_model_loads(self):
        G = self.G
        tts = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, 'vendredi_speakers')
            folder.mkdir()
            ref = tone(folder / 'speaker_1.wav', 9, 200)
            out = io.StringIO()
            with patch.object(G, 'TTS', tts), contextlib.redirect_stdout(out), \
                    self.assertRaises(G.ScriptError) as caught:
                G.generate_meditation('[1, FR]\nBonjour.\n[2, FR]\nSalut.\n',
                                      str(Path(tmp, 'out.wav')), [[ref], []], None, [])
        tts.assert_not_called()
        self.assertIn('No reference file for voice 2', str(caught.exception))
        self.assertIn('--voice 2 FILE', str(caught.exception))
        self.assertIn('[!] Voice 1: speaker_1.wav: a Who speaks? listening sample', out.getvalue())
        self.assertIn('[!] Voice 1: Only 9.0 s', out.getvalue())
        self.assertTrue(issubclass(G.ScriptError, ValueError))

    def test_main_reports_a_script_error_without_a_traceback(self):
        G = self.G
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, 'm.txt')
            script.write_text('[2, FR]\nSalut.\n', encoding='utf-8')
            ref = tone(Path(tmp, 'a.wav'), 20, 200)
            out = io.StringIO()
            argv = ['g.py', str(script), str(Path(tmp, 'o.wav')), '--voice', '1', ref]
            with patch.object(sys, 'argv', argv), patch.object(G, 'TTS', Mock()), \
                    contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as caught:
                G.main()
        self.assertEqual(caught.exception.code, 1)
        self.assertIn('[ERR] No reference file for voice 2', out.getvalue())


class WhoSpeaksSampleTests(unittest.TestCase):
    def test_sample_name(self):
        import speaker_select as SS
        self.assertEqual(SS.sample_name(3), 'speaker_3_listen.wav')

    def test_play_uses_the_sample_named_by_the_profile_or_the_old_name(self):
        from test_clonage_regressions import FakeWidget, extract_functions
        FakeWidget.entries, FakeWidget.labels = {}, {}
        commands, callbacks, played = [], {}, []

        class Variable:
            def __init__(self, value='', **kwargs):
                self.value, self.callbacks = value, []
            def get(self): return self.value
            def set(self, value):
                self.value = value
                for callback in self.callbacks: callback()
            def trace_add(self, mode, callback): self.callbacks.append(callback)

        class Widget(FakeWidget):
            def __setitem__(self, key, value): pass

        tk = types.SimpleNamespace(**{k: Widget for k in ('Frame', 'Label', 'Entry', 'Checkbutton', 'Button')},
                                   StringVar=Variable, BooleanVar=Variable)
        buttons = []
        def make_widget(*args, **kwargs):
            w = Widget(*args, **kwargs)
            if 'command' in kwargs:
                buttons.append((kwargs.get('text'), kwargs['command']))
            return w
        tk.Button = make_widget
        namespace = dict(tk=tk, ttk=types.SimpleNamespace(Combobox=Widget), os=os, sys=sys,
                         re=__import__('re'), json=json, DIR_VOICES='/v', DIR_OUTPUT='/o', SCRIPTS_DIR='/s',
                         scrollable_tab=lambda *a: (Widget(), Widget()),
                         add_row=lambda parent, label, var, *a, **k: FakeWidget.entries.__setitem__(label, var),
                         add_console=lambda *a: Widget(),
                         make_btn=lambda parent, text, cb, row: (callbacks.__setitem__(text, cb), (Widget(), Widget()))[1],
                         run_cmd=lambda command, console, btn, stop_btn=None, line_callback=None:
                             commands.append(line_callback),
                         log=lambda console, text: None,
                         play_toggle=lambda path, button: played.append(path))
        extract_functions('xtts_studio.py', {'tab_extract'}, namespace)['tab_extract'](None)
        play = dict(buttons)['> Play']
        FakeWidget.entries['Audio/Video source'].set('/in/talk.mp3')
        callbacks['[?] Who speaks?'](None)
        on_line = commands[-1]
        with tempfile.TemporaryDirectory() as tmp:
            for voices, expected in (
                    ([{'number': 1, 'seconds': 60, 'sample': 'speaker_1_listen.wav'}], 'speaker_1_listen.wav'),
                    ([{'number': 1, 'seconds': 60}], 'speaker_1.wav')):      # a 3.11.0 profile
                profile = os.path.join(tmp, 'speakers.json')
                Path(profile).write_text(json.dumps({'speakers': voices}))
                on_line(f'SPEAKERS_JSON={profile}')
                FakeWidget.entries['Voice to keep'].set('1  (1m00s)')
                play()
                self.assertEqual(played[-1], os.path.join(tmp, expected))


if __name__ == '__main__':
    unittest.main(verbosity=2)
