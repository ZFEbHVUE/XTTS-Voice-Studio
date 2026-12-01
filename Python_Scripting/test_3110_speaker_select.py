"""3.11.0: Who speaks? and keep one voice, whole phrases, calibrated threshold.

The speaker encoder is simulated: a voice is a pure tone, and a window that
holds two tones gets a mix of their embeddings, as a real encoder does with two
speakers. Real speech was checked separately (CHANGELOG 3.11.0).

    python -m unittest test_3110_speaker_select -v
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
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy.fft  # noqa: E402,F401  (loaded once, before any patch of sys.modules)
import extract_voices as EV  # noqa: E402
import speaker_select as SS  # noqa: E402

SR = 16000
DIM = 16
_rng = np.random.default_rng(7)
VEC = {k: SS.unit(_rng.normal(size=DIM)) for k in 'ABC'}
ROOM = SS.unit(_rng.normal(size=DIM))
FREQ = {'A': 200., 'B': 330., 'C': 470.}


class ToneEncoder:
    """Voice = tone frequency; a chunk with two tones embeds as their mix."""
    def __init__(self, *args, **kwargs):
        self.calls = 0

    def embed(self, audio, sr=None):
        self.calls += 1
        x = np.asarray(audio, dtype=float)
        t = np.arange(len(x)) / sr
        power = {k: np.hypot(x @ np.sin(2 * np.pi * f * t), x @ np.cos(2 * np.pi * f * t))
                 for k, f in FREQ.items()}
        total = sum(power.values()) or 1.
        noise = np.random.default_rng(int(np.abs(x).sum() * 1e3) % 2**32).normal(size=DIM) * .08
        v = sum(power[k] / total * VEC[k] for k in VEC) + .6 * ROOM + noise
        return v / np.linalg.norm(v)


def tone(kind, seconds, amp=.3):
    t = np.arange(int(round(seconds * SR))) / SR
    return (amp * np.sin(2 * np.pi * FREQ[kind] * t)).astype(np.float32)


def recording(plan, gap=.5):
    """plan: list of phrases; a phrase is [(voice, seconds), ...] with no pause inside.
    Returns (audio, phrases [(start, end)], truth [(start, end, voice)])."""
    parts, phrases, truth, t = [np.zeros(int(gap * SR), np.float32)], [], [], gap
    for phrase in plan:
        start = t
        for voice, seconds in phrase:
            parts.append(tone(voice, seconds))
            truth.append((t, t + seconds, voice))
            t += seconds
        phrases.append((start, t))
        parts.append(np.zeros(int(gap * SR), np.float32))
        t += gap
    return np.concatenate(parts), phrases, truth


def voice_of(interval, truth):
    a, b = interval
    share = {}
    for s, e, v in truth:
        share[v] = share.get(v, 0.) + max(0., min(b, e) - max(a, s))
    return max(share, key=share.get)


class PhraseTests(unittest.TestCase):
    def test_long_run_is_cut_at_its_quietest_point(self):
        y = tone('A', 20.)
        y[int(9.0 * SR):int(9.1 * SR)] *= .05
        pieces = SS.split_long_phrases(y, SR, [(0., 20.)])
        self.assertTrue(all(b - a <= SS.MAX_PHRASE_S for a, b in pieces))
        self.assertEqual(pieces[0][0], 0.)
        self.assertEqual(pieces[-1][1], 20.)
        for (a, b), (c, d) in zip(pieces, pieces[1:]):
            self.assertEqual(b, c)
        self.assertTrue(any(9.0 <= b <= 9.1 for _, b in pieces[:-1]), pieces)

    def test_short_phrases_are_left_alone(self):
        self.assertEqual(SS.split_long_phrases(tone('A', 5.), SR, [(0., 2.), (2.5, 7.)]),
                         [(0., 2.), (2.5, 7.)])

    def test_windows_cover_long_phrases_and_skip_short_ones(self):
        windows = SS.speech_windows([(0., .6), (1., 2.5), (3., 8.)])
        self.assertEqual(windows[0], (1, 1., 2.5))
        long = [w for w in windows if w[0] == 2]
        self.assertEqual(long[0][1], 3.)
        self.assertAlmostEqual(long[-1][2], 8.)


class DiscoveryTests(unittest.TestCase):
    def test_one_speaker_stays_one_voice(self):
        y, phrases, _ = recording([[('A', s)] for s in (1.5, 3., 6., 2., 4.5, 2.5, 5., 3.5)])
        voices, cuts = SS.discover(y, SR, phrases, ToneEncoder())
        self.assertEqual(len(voices), 1)
        self.assertEqual(cuts, [])
        self.assertEqual(voices[0]['phrases'], 8)

    def test_two_speakers_and_a_third_short_one(self):
        plan = [[('A', 4.)], [('B', 3.)], [('A', 5.)], [('B', 2.5)], [('A', 6.)],
                [('C', 2.5)], [('A', 3.)], [('B', 4.)], [('A', 4.)]]
        y, phrases, truth = recording(plan)
        voices, cuts = SS.discover(y, SR, phrases, ToneEncoder())
        self.assertEqual([voice_of(v['sample'][0], truth) for v in voices], ['A', 'B', 'C'])
        for voice, expected in zip(voices, 'ABC'):
            self.assertTrue(all(voice_of(w[1:3], truth) == expected for w in voice['members']))
        self.assertTrue(voices[2]['minor'])
        self.assertGreaterEqual(min(cuts), SS.MIN_SEPARATION)
        self.assertEqual([v['number'] for v in voices], [1, 2, 3])
        self.assertGreater(voices[0]['seconds'], voices[1]['seconds'])

    def test_sample_is_made_of_whole_phrases_of_the_voice(self):
        y, phrases, truth = recording([[('A', 4.)], [('B', 3.)], [('A', 5.)], [('B', 4.)], [('A', 3.)]])
        voices, _ = SS.discover(y, SR, phrases, ToneEncoder())
        for voice in voices:
            self.assertTrue(set(voice['sample']) <= set(phrases))
            self.assertEqual({voice_of(i, truth) for i in voice['sample']},
                             {voice_of(voice['sample'][0], truth)})
        self.assertGreaterEqual(sum(b - a for a, b in voices[0]['sample']), SS.SAMPLE_S)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.y, self.phrases, self.truth = recording([
            [('A', 4.)], [('B', 3.)], [('A', 3.), ('B', 1.5)], [('A', .6)], [('A', 5.)],
            [('B', 4.)], [('A', 3.)]])
        self.encoder = ToneEncoder()
        voices, _ = SS.discover(self.y, SR, self.phrases, self.encoder)
        self.centroids = {v['number']: v['centroid'] for v in voices}
        self.a = next(v['number'] for v in voices if voice_of(v['sample'][0], self.truth) == 'A')

    def test_pure_phrases_kept_mixed_and_short_to_review_others_dropped(self):
        regions, calibration = SS.select_phrases(self.y, SR, self.phrases, self.encoder,
                                                 self.centroids, {self.a})
        self.assertEqual([r.label for r in regions],
                         ['target', 'other', 'unknown', 'unknown', 'target', 'other', 'target'])
        self.assertEqual(regions[2].reason, 'voice_change_inside_phrase')
        self.assertEqual(regions[3].reason, 'too_short_to_identify')
        self.assertIn('midway', calibration['rule'])
        self.assertTrue(all(r.score >= calibration['threshold'] for r in regions if r.label == 'target'))

    def test_close_second_voice_makes_a_phrase_ambiguous(self):
        a, b = self.phrases[0]
        e = self.encoder.embed(self.y[int(round(a * SR)):int(round(b * SR))], sr=SR)
        twin = SS.unit(e + .15 * VEC['B'])            # nearly as close as the voice itself
        regions, _ = SS.select_phrases(self.y, SR, self.phrases[:1], self.encoder,
                                       {1: e, 2: twin}, {1})
        self.assertEqual((regions[0].label, regions[0].reason), ('unknown', 'ambiguous_between_voices'))

    def test_unknown_voice_number_is_refused(self):
        with self.assertRaises(ValueError):
            SS.select_phrases(self.y, SR, self.phrases, self.encoder, self.centroids, {9})


class CalibrationTests(unittest.TestCase):
    def test_gap_overlap_one_voice_and_floor(self):
        gap = SS.calibrate([.80, .85, .90, .88], [.10, .20, .30])
        self.assertTrue(.28 < gap['threshold'] < .82, gap)
        self.assertIn('midway', gap['rule'])
        overlap = SS.calibrate([.40, .70, .80], [.30, .50, .60])
        self.assertAlmostEqual(overlap['threshold'], float(np.percentile([.30, .50, .60], 90)))
        self.assertIn('overlap', overlap['rule'])
        alone = SS.calibrate([.80, .82, .84, .86, .30], [])
        self.assertTrue(.30 < alone['threshold'] < .80, alone)
        self.assertEqual(SS.calibrate([.20, .22, .24], [])['threshold'], SS.SCORE_FLOOR)
        self.assertIsNone(SS.calibrate([], [.5])['threshold'])


class ProfileTests(unittest.TestCase):
    def test_round_trip_version_and_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, 'talk.wav')
            Path(source).write_bytes(b'x')
            voices = [dict(number=1, seconds=12.3, phrases=4, windows=9, median_f0=201.2,
                           self_score=.81, minor=False, centroid=VEC['A'] * 3)]
            path = os.path.join(tmp, 'talk_speakers', 'speakers.json')
            settings = dict(min_silence=.15, dereverberate='none', remove_music=False, demucs_model=None)
            SS.write_profile(path, source, settings, voices, [.4])
            profile = SS.load_profile(path)
            self.assertAlmostEqual(float(np.linalg.norm(profile['centroids'][1])), 1.)
            self.assertEqual(SS.source_changes(profile, source, settings), [])
            other = os.path.join(tmp, 'other.wav')
            Path(other).write_bytes(b'y')
            notes = SS.source_changes(profile, other, dict(settings, min_silence=.3))
            self.assertTrue(any('voice numbers refer to that recording' in n for n in notes))
            self.assertTrue(any(n.startswith('min_silence') for n in notes))
            body = json.loads(Path(path).read_text())
            body['version'] = 99
            Path(path).write_text(json.dumps(body))
            with self.assertRaises(ValueError):
                SS.load_profile(path)

    def test_voice_numbers(self):
        self.assertEqual(SS.parse_speaker_numbers('2'), [2])
        self.assertEqual(SS.parse_speaker_numbers('3, 1'), [1, 3])
        self.assertEqual(SS.parse_speaker_numbers('1 3'), [1, 3])
        for bad in ('', 'a', '0', '1-3'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SS.parse_speaker_numbers(bad)


def _pitch(audio, sr, device='cpu'):
    return np.full(50, 210.), np.ones(50, bool), 1., 160


class PipelineTests(unittest.TestCase):
    def run_main(self, *argv):
        out = io.StringIO()
        with patch.object(sys, 'argv', ['extract_voices.py', *argv]), contextlib.redirect_stdout(out):
            EV.main()
        return out.getvalue()

    def test_who_speaks_then_keep_one_voice(self):
        y, phrases, truth = recording([[('A', 4.)], [('B', 3.)], [('A', 5.)], [('B', 4.)],
                                       [('A', 2.), ('B', 2.)], [('A', 3.)]])
        fake_identity = types.SimpleNamespace(SpeakerEncoder=ToneEncoder)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(sys.modules, {'speaker_identity': fake_identity}), \
                patch.object(EV, '_estimate_pitch', _pitch):
            import soundfile as sf
            source = os.path.join(tmp, 'talk.wav')
            sf.write(source, y, SR)
            folder = os.path.join(tmp, 'talk_speakers')
            os.makedirs(folder)
            Path(folder, 'speaker_7.wav').write_bytes(b'old')
            log = self.run_main(source, '--speakers', '--device', 'cpu')
            self.assertIn(f'SPEAKERS_JSON={folder}/speakers.json', log)
            self.assertEqual(sorted(os.listdir(folder)), ['speaker_1_listen.wav', 'speaker_2_listen.wav', 'speakers.json'])
            profile = json.loads(Path(folder, 'speakers.json').read_text())
            self.assertEqual(profile['speakers'][0]['median_f0'], 210.)
            target = next(s['number'] for s in profile['speakers'] if s['seconds'] > 10)
            output = os.path.join(tmp, 'her.wav')
            log = self.run_main(source, output, '--speaker', str(target), '--profile',
                                os.path.join(folder, 'speakers.json'), '--device', 'cpu')
            kept, _ = sf.read(output)
            self.assertEqual(len(kept), len(y))           # --silence auto keeps the timeline
            report = json.loads(Path(tmp, 'her_separation.json').read_text())
            self.assertEqual(report['method'], 'speaker')
            self.assertEqual(report['voices'], [target])
            for r in report['regions']:
                if r['label'] == 'target':
                    self.assertEqual(voice_of((r['start'], r['end']), truth), 'A')
            self.assertEqual(sum(r['label'] == 'target' for r in report['regions']), 3)
            self.assertTrue(os.path.exists(os.path.join(tmp, 'her_review.wav')))
            self.assertIn('Threshold', log)

    def test_cli_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, 'talk.wav')
            Path(source).touch()
            out = os.path.join(tmp, 'out', 'her.wav')
            with patch.object(EV, 'sf', object()), patch.object(EV, 'librosa', object()):
                with patch.object(EV, 'analyze_speakers') as analyze:
                    self.run_main(source, '--speakers')
                self.assertEqual(analyze.call_args.args[1],
                                 os.path.join(tmp, 'talk_speakers', 'speakers.json'))
                with patch.object(EV, 'analyze_speakers') as analyze:
                    self.run_main(source, out, '--speakers')
                self.assertEqual(analyze.call_args.args[1],
                                 os.path.join(tmp, 'out', 'talk_speakers', 'speakers.json'))
                for argv in ((source, out, '--speaker', '1'),                      # no profile yet
                             (source, out, '--speakers', '--speaker', '1'),
                             (source, out, '--speakers', '--method', 'sepformer'),
                             (source, out, '--speakers', '--female-ref', source),
                             (source, out, '--speakers', '--analyze')):
                    with self.subTest(argv=argv[2:]), self.assertRaises(SystemExit), \
                            contextlib.redirect_stderr(io.StringIO()):
                        self.run_main(*argv)
                profile = os.path.join(tmp, 'out', 'talk_speakers', 'speakers.json')
                os.makedirs(os.path.dirname(profile))
                Path(profile).touch()
                with patch.object(EV, 'process_speaker') as keep:
                    self.run_main(source, out, '--speaker', '3,1', '--split-output')
                self.assertEqual(keep.call_args.args[2:5], (profile, [1, 3], source))

    def test_video_source_names_the_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, 'show.mp4')
            Path(video).touch()
            with patch.object(EV, 'sf', object()), patch.object(EV, 'librosa', object()), \
                    patch.object(EV.subprocess, 'run'), patch.object(EV, 'analyze_speakers') as analyze:
                self.run_main(video, '--speakers')
            self.assertEqual(analyze.call_args.args[1], os.path.join(tmp, 'show_speakers', 'speakers.json'))
            self.assertEqual(analyze.call_args.args[2], video)


class GuiTests(unittest.TestCase):
    def test_who_speaks_fills_the_list_and_separate_keeps_that_voice(self):
        from test_clonage_regressions import FakeWidget, extract_functions
        FakeWidget.entries = {}
        FakeWidget.labels = {}
        commands, callbacks, values = [], {}, {}

        class Variable:
            def __init__(self, value='', **kwargs):
                self.value, self.callbacks = value, []
            def get(self): return self.value
            def set(self, value):
                self.value = value
                for callback in self.callbacks: callback()
            def trace_add(self, mode, callback): self.callbacks.append(callback)

        class Widget(FakeWidget):
            def __setitem__(self, key, value): values[key] = value

        tk = types.SimpleNamespace(**{k: Widget for k in ('Frame', 'Label', 'Entry', 'Checkbutton', 'Button')},
                                   StringVar=Variable, BooleanVar=Variable)
        def add_row(parent, label, var, *args, **kwargs): FakeWidget.entries[label] = var
        def make_btn(parent, text, callback, row): callbacks[text] = callback; return Widget(), Widget()
        def run_cmd(command, console, btn, stop_btn=None, line_callback=None):
            commands.append((command, line_callback))
        logs = []
        namespace = dict(tk=tk, ttk=types.SimpleNamespace(Combobox=Widget), os=os, sys=sys, re=__import__('re'),
                         json=json, DIR_VOICES='/voices', DIR_OUTPUT='/output', SCRIPTS_DIR='/scripts',
                         scrollable_tab=lambda *a: (Widget(), Widget()), add_row=add_row,
                         add_console=lambda *a: Widget(), make_btn=make_btn, run_cmd=run_cmd,
                         log=lambda console, text: logs.append(text), play_toggle=lambda *a: None)
        extract_functions('xtts_studio.py', {'tab_extract'}, namespace)['tab_extract'](None)
        FakeWidget.entries['Audio/Video source'].set('/in/talk.mp3')
        FakeWidget.entries['Output (wav/mp3)'].set('/out/her.wav')
        callbacks['[?] Who speaks?'](None)
        command, on_line = commands[-1]
        self.assertEqual(command[2:4], ['/in/talk.mp3', '/out/her.wav'])
        self.assertIn('--speakers', command)
        self.assertNotIn('--keep', command)
        with tempfile.TemporaryDirectory() as tmp:
            profile = os.path.join(tmp, 'speakers.json')
            Path(profile).write_text(json.dumps({'speakers': [
                {'number': 1, 'seconds': 588.4, 'median_f0': 196.2, 'minor': False},
                {'number': 2, 'seconds': 2.0, 'median_f0': None, 'minor': True}]}))
            on_line('some log line')
            on_line(f'SPEAKERS_JSON={profile}\n')
            self.assertEqual(values['values'], ['1  (9m48s, 196 Hz)', '2  (2s, minor)'])
            FakeWidget.entries['Voice to keep'].set('1  (9m48s, 196 Hz)')
            callbacks['>  Separate'](None)
            command, _ = commands[-1]
            self.assertEqual(command[command.index('--speaker') + 1], '1')
            self.assertEqual(command[command.index('--profile') + 1], profile)
            self.assertNotIn('--split-output', command)
            count = len(commands)
            FakeWidget.entries['Female solo reference'].set('/voices/her solo.wav')
            callbacks['>  Separate'](None)
            self.assertEqual(len(commands), count)
            self.assertTrue(any('not both' in text for text in logs))
            FakeWidget.entries['Audio/Video source'].set('/in/other.mp3')   # a new source forgets the voices
            self.assertEqual(FakeWidget.entries['Voice to keep'].get(), '')
            self.assertEqual(values['values'], [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
