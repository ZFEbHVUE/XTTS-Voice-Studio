"""3.11.5: broken XTTS takes (guttural pitchless breath, or far too long) are rendered again."""
import unittest

import numpy as np
from pydub import AudioSegment

import take_guard as G

SR = 24000


def voiced(seconds, f0=200.0, syllables_hz=4.0, seed=0):
    t = np.arange(int(seconds * SR)) / SR
    f = f0 * (1 + 0.08 * np.sin(2 * np.pi * 0.7 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 12))
    env = np.clip(np.sin(np.pi * syllables_hz * t), 0, None) ** 0.5
    return 0.3 * x * env / np.max(np.abs(x))


def noise(seconds, seed=1):
    rng = np.random.default_rng(seed)
    return 0.3 * rng.standard_normal(int(seconds * SR))


def segment(x):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    return AudioSegment(pcm.tobytes(), frame_rate=SR, sample_width=2, channels=1)


class SuspectTest(unittest.TestCase):
    def test_clean_speech_passes(self):
        self.assertIsNone(G.suspect(voiced(3.0), SR, 'un deux trois quatre cinq six sept huit'))

    def test_short_fricatives_pass(self):
        x = np.concatenate([voiced(1.0), noise(0.2), voiced(1.0), noise(0.25), voiced(1.0)])
        self.assertIsNone(G.suspect(x, SR, 'un deux trois quatre cinq six sept huit'))

    def test_guttural_breath_is_caught(self):
        x = np.concatenate([voiced(1.5), noise(1.5), voiced(1.5)])
        self.assertIn('pitchless', G.suspect(x, SR, 'un deux trois quatre cinq six sept huit'))

    def test_take_far_too_long_is_caught(self):
        reason = G.suspect(voiced(9.0), SR, 'Une cassette.', speed=1.0)
        self.assertIn('words', reason)

    def test_slow_speed_allows_longer_takes(self):
        text = 'un deux trois quatre cinq six sept huit neuf dix'
        self.assertIsNotNone(G.suspect(voiced(7.0), SR, text, speed=1.0))
        self.assertIsNone(G.suspect(voiced(7.0), SR, text, speed=0.6))

    def test_silence_and_tiny_takes(self):
        self.assertIsNone(G.suspect(np.zeros(SR), SR, 'Bonjour.'))
        self.assertIsNone(G.suspect(voiced(0.02), SR, 'Oui.'))


class GuardedTest(unittest.TestCase):
    text = 'un deux trois quatre cinq six sept huit'

    def test_retries_until_clean(self):
        seeds = []
        def render(seed):
            seeds.append(seed)
            return segment(np.concatenate([voiced(1.5), noise(1.5), voiced(1.5)]) if len(seeds) == 1
                           else voiced(3.0))
        logs = []
        out = G.guarded(render, self.text, 1.0, 42, retries=3, log=logs.append)
        self.assertEqual(seeds, [42, 1042])
        self.assertAlmostEqual(len(out) / 1000, 3.0, places=2)
        self.assertTrue(any('Retrying' in l for l in logs))

    def test_keeps_least_broken_when_all_fail(self):
        lengths = iter([2.0, 0.9, 1.6, 1.2])
        def render(seed):
            return segment(np.concatenate([voiced(1.5), noise(next(lengths)), voiced(1.5)]))
        logs = []
        out = G.guarded(render, self.text, 1.0, 7, retries=3, log=logs.append)
        self.assertAlmostEqual(len(out) / 1000, 3.9, places=2)
        self.assertIn('least broken', logs[-1])

    def test_off_renders_once(self):
        calls = []
        G.guarded(lambda s: calls.append(s) or segment(noise(2.0)), self.text, 1.0, 5, retries=0)
        self.assertEqual(calls, [5])

    def test_random_seed_stays_random(self):
        seeds = []
        def render(seed):
            seeds.append(seed)
            return segment(noise(2.0) if len(seeds) == 1 else voiced(3.0))
        G.guarded(render, self.text, 1.0, None, retries=2, log=lambda m: None,
                  rng=np.random.default_rng(3))
        self.assertIsNone(seeds[0])
        self.assertIsInstance(seeds[1], int)


class GeneratorWiringTest(unittest.TestCase):
    def test_generator_guards_every_take_and_has_an_option(self):
        with open('guided_meditation_generator_v23.py', encoding='utf-8') as handle:
            src = handle.read()
        self.assertIn('_TG.guarded(render_once', src)
        self.assertIn("'--take-guard'", src)
        self.assertIn('TAKE_GUARD_RETRIES = 3', src)


if __name__ == '__main__':
    unittest.main()
