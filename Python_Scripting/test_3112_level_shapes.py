"""3.11.2: a second level and a shape for Beat level, a segment's music and the
global music under a segment.

    xvfb-run -a python -m unittest test_3112_level_shapes -v
"""
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import brainwave_studio as B  # noqa: E402

SR = 44100
N = 2001
POS = np.arange(N)


def db(x):
    return 20.0 * np.log10(np.asarray(x, dtype=float))


class ShapeTests(unittest.TestCase):
    def test_start_middle_and_end_of_each_shape(self):
        expected = {"ramp": (0, -10, -20), "triangle": (-20, 0, -20),
                    "gaussian": (-20, 0, -20), "high-pass": (-20, None, 0),
                    "low-pass": (0, None, -20)}
        for shape, (start, middle, end) in expected.items():
            with self.subTest(shape=shape):
                g = db(B.level_curve(1.0, 0.1, shape, N, POS))
                self.assertAlmostEqual(g[0], start, places=6)
                self.assertAlmostEqual(g[-1], end, places=6)
                if middle is not None:
                    self.assertAlmostEqual(g[N // 2], middle, places=6)

    def test_low_pass_holds_then_slopes_and_high_pass_is_its_mirror(self):
        lp = db(B.level_curve(1.0, 0.1, "low-pass", N, POS))
        hp = db(B.level_curve(1.0, 0.1, "high-pass", N, POS))
        self.assertTrue(np.all(np.diff(lp) <= 1e-12))
        self.assertGreater(lp[int(0.3 * N)], -0.5)                  # held near the first value
        slope = np.diff(lp[int(0.75 * N):])                          # a straight line in dB
        self.assertLess(np.ptp(slope) / abs(slope.mean()), 0.05)
        np.testing.assert_allclose(hp, lp[::-1], atol=1e-9)

    def test_second_value_above_the_first_turns_the_shape_over(self):
        tri = db(B.level_curve(0.1, 1.0, "triangle", N, POS))
        self.assertAlmostEqual(tri[0], 0.0, places=6)
        self.assertAlmostEqual(tri[N // 2], -20.0, places=6)

    def test_constant_without_a_second_value(self):
        self.assertEqual(B.segment_gain({"tone_level": 0.3}, "tone", 1.0, 100), 0.3)
        self.assertEqual(B.segment_gain({}, "global", 0.4, 100), 0.4)
        np.testing.assert_array_equal(B.level_curve(0.3, None, "ramp", 10, np.arange(10)),
                                      np.full(10, 0.3))

    def test_a_level_of_zero_stays_finite(self):
        g = B.level_curve(0.0, 0.5, "ramp", N, POS)
        self.assertTrue(np.isfinite(g).all())
        self.assertLessEqual(g[0], 1e-6)
        self.assertAlmostEqual(g[-1], 0.5)

    def test_unknown_shape_is_refused(self):
        with self.assertRaises(ValueError):
            B.shape_weight("square", [0.5])

    def test_texts(self):
        self.assertEqual(B.level_shape_text("ramp", 0, -20), "0 -> -20 dB")
        self.assertEqual(B.level_shape_text("triangle", 0, -20), "-20 -> 0 -> -20 dB")
        self.assertEqual(B.level_shape_text("low-pass", 0, -20), "0 held, then -> -20 dB")


def seg(**kw):
    base = {"mode": "binaural", "carrier": 200, "beat": 6, "duration": 2}
    base.update(kw)
    return base


class SegmentTests(unittest.TestCase):
    def test_validation(self):
        s = B.validate_segment(seg(tone_level=0.5, tone_level2=0.05))
        self.assertEqual((s["tone_level2"], s["tone_shape"]), (0.05, "ramp"))
        s = B.validate_segment(seg(tone_shape="gaussian"))            # no second value
        self.assertNotIn("tone_shape", s)
        s = B.validate_segment(seg(music_level2=0.1, music_shape="triangle"))
        self.assertNotIn("music_level2", s)                           # no music: dropped
        for bad in ({"tone_level2": -0.1}, {"tone_level2": float("nan")},
                    {"global_level2": 0.2, "global_shape": "square"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                B.validate_segment(seg(**bad))

    def test_text_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            music = os.path.join(tmp, "m.wav")
            write_wav(music, np.zeros((100, 2)))
            segs = [B.validate_segment(seg(tone_level=0.5, tone_level2=0.05, tone_shape="high-pass",
                                           music=music, music_level=0.25, music_level2=0.02,
                                           music_shape="gaussian", global_level=0.4,
                                           global_level2=0.04, global_shape="low-pass")),
                    B.validate_segment(seg(global_level2=0.3))]
            text = B.segments_to_text(segs)
            back = [B.validate_segment(s) for s in B.parse_segments(text)]
        for a, b in zip(segs, back):
            for k1, k2, ks in B.LEVEL_KEYS.values():
                self.assertEqual((a.get(k2), a.get(ks)), (b.get(k2), b.get(ks)))
        self.assertIn('"tone_shape": \'high-pass\'', text)
        self.assertIn('"global_level2": 0.3', text)


def write_wav(path, stereo, sr=SR):
    with wave.open(str(path), "w") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.asarray(stereo) * 32767).astype(np.int16).tobytes())


class RenderTests(unittest.TestCase):
    """The tones and the music are replaced by constant ones, so what comes out
    is the gain curve itself."""
    def setUp(self):
        self.tb = B.ToneToolbox(SR)
        self.tb.binaural = lambda c, b, d, **kw: np.ones((self.tb._n(d), 2))

        def ones_stream(s, block=None):
            left, block = self.tb._n(s["duration"]), block or 1000
            while left > 0:
                m = min(block, left)
                left -= m
                yield np.ones((m, 2))
        self.tb._seg_stream = ones_stream

    def test_the_stream_follows_the_curve_across_blocks(self):
        s = B.validate_segment(seg(duration=1, tone_level=1.0, tone_level2=0.1, tone_shape="triangle"))
        out = np.concatenate(list(self.tb._seg_stream_ex(s, 777, {}, 0.0)))[:, 0]
        n = self.tb._n(1)
        np.testing.assert_allclose(out, B.level_curve(1.0, 0.1, "triangle", n, np.arange(n)), rtol=1e-12)

    def test_music_curve_in_the_stream_and_in_memory(self):
        music = np.ones((SR // 3, 2))
        s = B.validate_segment(seg(duration=1, tone_level=0.5, music="m.wav", music_level=0.2,
                                   music_level2=0.02, music_shape="gaussian"))
        n = self.tb._n(1)
        expect = 0.5 + B.level_curve(0.2, 0.02, "gaussian", n, np.arange(n))
        stream = np.concatenate(list(self.tb._seg_stream_ex(s, 500, {s["music"]: music}, 0.0)))[:, 0]
        np.testing.assert_allclose(stream, expect, rtol=1e-12)
        with patch.object(B, "load_music", lambda p, sr: music):
            mem = self.tb.build_session([s], fade=0.0, xfade=0.0)[:, 0]
        np.testing.assert_allclose(mem, expect, rtol=1e-12)

    def test_preview_render_takes_the_pair(self):
        out = self.tb.render("binaural", 200, 6, 1, fade=0.0, tone_level=1.0,
                             tone_level2=0.1, tone_shape="ramp")[:, 0]
        n = self.tb._n(1)
        np.testing.assert_allclose(out, B.level_curve(1.0, 0.1, "ramp", n, np.arange(n)), rtol=1e-12)

    def test_global_level_follows_each_segment_and_glides_at_the_join(self):
        segs = [B.validate_segment(seg(duration=2, global_level=1.0, global_level2=0.1)),
                B.validate_segment(seg(duration=2, global_level=0.5))]
        nx, n = self.tb._n(0.5), self.tb._n(2)
        g = self.tb._global_gain(segs, 0.5, 0.25, 0, 2 * n - nx)
        self.assertAlmostEqual(g[0], 1.0)
        start2 = n - nx
        np.testing.assert_allclose(g[:start2], B.level_curve(1.0, 0.1, "ramp", n, np.arange(start2)))
        self.assertAlmostEqual(g[-1], 0.5)
        self.assertLess(np.max(np.abs(np.diff(g))), 1e-3)            # no jump at the join

    def test_a_rising_level_gets_the_headroom_of_its_peak(self):
        tb = B.ToneToolbox(SR)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "s.wav")
            tb.stream_session([seg(duration=2, tone_level=0.05, tone_level2=1.0, drone=0.3,
                                   level_drone=True)], out, fade=0.0, xfade=0.0)
            with wave.open(out) as w:
                data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        self.assertLessEqual(np.abs(data).max() / 32767, 0.9 + 1e-3)
        quarter = len(data) // 4
        self.assertGreater(np.abs(data[-quarter:]).max(), 5 * np.abs(data[:quarter]).max())


def _display():
    if not os.environ.get("DISPLAY"):
        return False
    try:
        import tkinter as tk
        tk.Tk().destroy()
        return True
    except Exception:
        return False


@unittest.skipUnless(_display(), "a display is needed (run under xvfb-run)")
class GuiTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        self.root = tk.Tk()
        self.addCleanup(self.root.destroy)
        self.app = B.BrainwaveStudio(self.root)
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        t = np.arange(SR) / SR
        self.music = os.path.join(self.td.name, "bed.wav")
        write_wav(self.music, np.stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1))

    def select(self, i):
        self.app.seg_list.selection_clear(0, "end")
        self.app.seg_list.selection_set(i)
        self.app._load_segment()

    def test_panel_pairs_go_into_the_segment_and_come_back(self):
        a = self.app
        a.duration.set(20)
        a.tone_db.set(0.0)
        a.lvl_env["tone"].set(True)
        a.lvl_db2["tone"].set(-20.0)
        a.lvl_shape["tone"].set("triangle")
        a._set_music_from_path(self.music, announce=False)
        a.music_db.set(-12.0)
        a.lvl_env["music"].set(True)
        a.lvl_db2["music"].set(-30.0)
        a.lvl_shape["music"].set("low-pass")
        cur = a._current_segment()
        self.assertAlmostEqual(cur["tone_level2"], 0.1)
        self.assertEqual(cur["tone_shape"], "triangle")
        self.assertAlmostEqual(db(cur["music_level2"]), -30.0)
        self.assertEqual(cur["music_shape"], "low-pass")
        a.add_segment()
        label = a.seg_list.get(0)
        self.assertIn("beat +0/-20dB tri", label)
        self.assertIn("-12/-30dB lp", label)
        a.lvl_env["tone"].set(False)                      # panel changed, segment reloaded
        a.lvl_env["music"].set(False)
        self.select(0)
        self.assertTrue(a.lvl_env["tone"].get())
        self.assertEqual(a.lvl_shape["tone"].get(), "triangle")
        self.assertAlmostEqual(a.lvl_db2["tone"].get(), -20.0)
        self.assertTrue(a.lvl_env["music"].get())
        self.assertEqual(a.lvl_shape["music"].get(), "low-pass")

    def test_play_passes_the_pairs_to_the_renderer(self):
        a = self.app
        a.lvl_env["tone"].set(True)
        a.lvl_db2["tone"].set(-20.0)
        a.lvl_shape["tone"].set("gaussian")
        seen = {}
        with patch.object(a.tb, "render", lambda *args, **kw: seen.update(kw) or np.zeros((10, 2))):
            a._render(1.0)
        self.assertAlmostEqual(seen["tone_level2"], 0.1)
        self.assertEqual(seen["tone_shape"], "gaussian")
        self.assertNotIn("music_level2", seen)

    def test_global_second_level_with_apply_apply_to_all_and_remove(self):
        a = self.app
        a.add_segment()
        a.add_segment()
        a._apply_global_music(self.music, 10 ** (-6 / 20), announce=False)
        self.select(0)
        a.global_db.set(-6.0)
        a.global_env.set(True)
        a.global_db2.set(-30.0)
        a.global_shape.set("high-pass")
        a.apply_global_level()
        s0, s1 = a.segments
        self.assertAlmostEqual(db(s0["global_level2"]), -30.0)
        self.assertEqual(s0["global_shape"], "high-pass")
        self.assertNotIn("global_level2", s1)
        self.assertIn("global -6/-30dB hp", a.seg_list.get(0))
        self.select(1)                                     # the boxes follow the selection
        self.assertFalse(a.global_env.get())
        self.select(0)
        self.assertTrue(a.global_env.get())
        self.assertEqual(a.global_shape.get(), "high-pass")
        a.update_segment()                                 # Update keeps what Apply set
        self.assertEqual(a.segments[0]["global_shape"], "high-pass")
        a.global_env.set(True)
        a.global_shape.set("gaussian")
        a.apply_global_to_all()
        self.assertEqual({s["global_shape"] for s in a.segments}, {"gaussian"})
        a.global_env.set(False)
        a.apply_global_to_all()
        self.assertFalse(any("global_level2" in s for s in a.segments))
        a.global_env.set(True)
        a.apply_global_to_all()
        a.clear_global_music()
        self.assertFalse(any("global_level2" in s or "global_shape" in s for s in a.segments))

    def test_a_saved_session_brings_its_shapes_back(self):
        a = self.app
        a.lvl_env["tone"].set(True)
        a.lvl_db2["tone"].set(-18.0)
        a.lvl_shape["tone"].set("high-pass")
        a.add_segment()
        path = os.path.join(self.td.name, "s.seg")
        with patch.object(B.filedialog, "asksaveasfilename", lambda **kw: path):
            a.save_session_file()
        a.clear_segments()
        with patch.object(B.filedialog, "askopenfilename", lambda **kw: path):
            a.load_session_file()
        self.assertEqual(a.segments[0]["tone_shape"], "high-pass")
        self.assertAlmostEqual(db(a.segments[0]["tone_level2"]), -18.0, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
