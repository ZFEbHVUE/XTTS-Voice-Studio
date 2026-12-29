"""3.12.0: in a script, Match prosody corrects the voice and keeps the reading."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import prosody_match as P

HERE = Path(__file__).resolve().parent


def target(mid, span):
    return SimpleNamespace(mid=mid, span=span, gaps=[], ends=[], formants=None, ceiling=5500.)


class SentenceTargetTests(unittest.TestCase):
    def test_the_voice_offset_is_removed_and_the_sentence_offset_kept(self):
        goal = P.sentence_target(target(93.6, 5.), target(90., 5.), 93.)
        self.assertAlmostEqual(goal.mid, 90.6)

    def test_an_outlying_sentence_is_brought_within_one_semitone(self):
        for mid, expected in ((97., 91.), (88., 89.)):
            self.assertAlmostEqual(P.sentence_target(target(mid, 5.), target(90., 5.), 93.).mid, expected)

    def test_range_is_only_moved_to_the_nearest_bound(self):
        for span, expected in ((5., 5.), (2., 3.), (9., 5.32)):
            self.assertAlmostEqual(P.sentence_target(target(90., span), target(90., 4.), 90.).span, expected)

    def test_the_reference_itself_is_not_changed(self):
        ref = target(90., 4.)
        P.sentence_target(target(97., 9.), ref, 93.)
        self.assertEqual((ref.mid, ref.span), (90., 4.))

    def test_each_voice_has_its_own_centre(self):
        P._READ.clear()
        one, two = P._voice_centre((1, 'a')), P._voice_centre((2, 'a'))
        self.assertEqual([one(90.), one(94.), one(92.)], [90., 92., 92.])
        self.assertEqual(two(80.), 80.)


class ScriptTests(unittest.TestCase):
    """Synthetic sentences 3 semitones above the reference, each with its own pitch."""

    @classmethod
    def setUpClass(cls):
        import soundfile as sf
        from pydub import AudioSegment
        from test_prosody_match import RATE, voice
        cls.rate, cls.folder = RATE, tempfile.TemporaryDirectory()
        path = Path(cls.folder.name) / 'real.wav'
        sf.write(path, voice(170, .3), RATE)
        cls.key = ((str(path), path.stat().st_mtime_ns, path.stat().st_size),)
        up = 170 * 2 ** (3 / 12)
        cls.pitches = [up * 2 ** (d / 12) for d in (0., .8, -.8, .5, -.5, .8, -.8)]
        cls.takes = [AudioSegment((voice(hz, .3) * 32767).astype('<i2').tobytes(),
                                  frame_rate=RATE, sample_width=2, channels=1) for hz in cls.pitches]

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def read(self, takes, strength=1., voice_num=1):
        P._READ.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            return [P.match_segment(t, self.key, strength, voice_num) for t in takes]

    def notes(self, takes):
        return np.array([P.Analysis(np.array(t.get_array_of_samples(), float) / 32768, self.rate).mid
                         for t in takes])

    def test_voice_is_lowered_and_sentences_stay_apart(self):
        before, after = self.notes(self.takes), self.notes(self.read(self.takes))
        ref = P._profile(self.key).mid
        self.assertLess(abs(np.median(after) - ref), .4)      # the pitches are centred on 0
        self.assertGreater(np.std(after[2:]), .6 * np.std(before[2:]))
        self.assertGreater(np.corrcoef(before[2:], after[2:])[0, 1], .9)

    def test_half_strength_goes_about_half_way(self):
        before, half = self.notes(self.takes), self.notes(self.read(self.takes, .5))
        full = self.notes(self.read(self.takes))
        ratio = np.median(before[2:] - half[2:]) / np.median(before[2:] - full[2:])
        self.assertTrue(.35 < ratio < .65, ratio)

    def test_a_sentence_in_place_is_returned_as_is(self):
        P._READ.clear()
        settled = self.read(self.takes)[0]
        with contextlib.redirect_stdout(io.StringIO()):
            P._READ.clear()
            again = P.match_segment(settled, self.key)
        self.assertIs(again, settled)

    def test_lengths_and_pauses_are_never_changed(self):
        self.assertEqual([len(t.raw_data) for t in self.takes],
                         [len(t.raw_data) for t in self.read(self.takes)])


class WiringTests(unittest.TestCase):
    def test_generator_options(self):
        src = (HERE / 'guided_meditation_generator_v23.py').read_text(encoding='utf-8')
        self.assertIn('MATCH_PROSODY = 0.0', src)
        self.assertIn("'--prosody-strength', type=int, choices=range(1, 101), default=100", src)
        self.assertIn('match_segment(take, fingerprints, strength, voice_num)', src)

    def test_gui_passes_and_saves_the_strength(self):
        src = (HERE / 'xtts_studio.py').read_text(encoding='utf-8')
        self.assertIn("['--match-prosody', '--prosody-strength', v_gen_strength.get()]", src)
        self.assertIn('prosody_strength = {v_gen_strength.get()}', src)
        self.assertIn("cfg.get('prosody_strength', '100')", src)

    def test_recordings_and_weights_are_ignored_by_git(self):
        self.assertIn('Voice_Lab/', (HERE.parent / '.gitignore').read_text(encoding='utf-8').splitlines())


if __name__ == '__main__':
    unittest.main()
