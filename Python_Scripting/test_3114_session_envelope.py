"""Session-wide global music, fixed times, custom ratios and live Tk labels."""
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import tkinter as tk
from tkinter import ttk

import brainwave_studio as B


def segment(duration=2.0, **kw):
    return dict(dict(mode="binaural", carrier=120, beat=4, duration=duration,
                     tone_level=0, global_level=.4, global_level2=.01,
                     global_shape="trapezoid smooth"), **kw)


def read_wav(path):
    with wave.open(str(path)) as f:
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, 2)


class FormatTests(unittest.TestCase):
    def test_custom_ratios_across_levels_and_invalid_inputs(self):
        for ratio in B.TRAPEZOID_TIMINGS:
            self.assertEqual(sum(B._trapezoid_phases(ratio)), 100)
        self.assertGreaterEqual(len(B.TRAPEZOID_TIMINGS), 16)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td, "music.wav")
            p.touch()
            s = segment(music=str(p))
            for which, (_, k2, ks) in B.LEVEL_KEYS.items():
                s.update({k2: .1, ks: "trapezoid smooth", which+"_timing": " 7 / 78 / 15 "})
            s = B.validate_segment(s)
            loaded = B.validate_segment(B.parse_segments(B.segments_to_text([s]))[0])
            for which in B.LEVEL_KEYS:
                self.assertEqual(loaded[which+"_timing"], "7/78/15")
                self.assertEqual(B.BrainwaveStudio._level_pair(which, -20, "trapezoid", "7/78/15")[
                                 which+"_timing"], "7/78/15")
        for bad in ("20/60/10", "0/70/30", "5/-5/100", "3/97", "a/b/c", None):
            with self.assertRaisesRegex(ValueError, "timing"):
                B._trapezoid_phases(bad)

    def test_session_and_inactive_choices_roundtrip_without_rewriting_old_files(self):
        s = segment(global_timing="7/78/15")
        bed = dict(music="Global/bed.flac", music_level=.25)
        base = B.segments_to_text([s], bed)
        self.assertNotIn("session_envelope", base)
        self.assertEqual(B.parse_global_music(base), bed)
        for scope in ("session", "segments"):
            for extra in (dict(shape="trapezoid smooth", attack_s=2, release_s=3),
                          dict(shape="trapezoid", timing="7/78/15"),
                          dict(shape="ramp", span_s=3.0, anchor="end")):
                record = dict(bed, scope=scope, session_envelope=dict(level=.4, level2=.02, **extra))
                text = B.segments_to_text([s], record)
                self.assertEqual(B.parse_global_music(text), record)
                self.assertEqual(B.parse_segments(text)[0]["global_timing"], "7/78/15")
        for e in (dict(shape="trapezoid", attack_s=2), dict(shape="trapezoid", timing="4/5/6"),
                  dict(shape="ramp", span_s=-2), dict(shape="ramp", attack_s=2),
                  dict(shape="ramp", span_s=1, anchor="side"), dict(shape="other")):
            with self.assertRaises(ValueError):
                B.checked_envelope(dict(level=.4, level2=.02, **e))
        with self.assertRaises(ValueError):
            B.parse_global_music("global_music = {'music':'x','scope':'session'}")


class EngineTests(unittest.TestCase):
    sr = 4000

    def setUp(self):
        self.tb = B.ToneToolbox(self.sr)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name, "bed.wav")
        self.segs = [segment(2), segment(3), segment(2)]
        self.bed = np.ones((1200, 2))  # Many music loops per segment.
        self.options = dict(music=self.bed, xfade=.5, fade=0)

    def test_ramp_follows_the_mixed_clock_once_in_memory_and_in_real_wav(self):
        # 2 + 3 + 2 - 2*0.5 = 6 s. Analytic ramp, independent of production helpers.
        env = dict(level=.04, level2=.4, shape="ramp")
        n = self.sr * 6
        expected = .04 * 10 ** (np.arange(n)/(n-1))
        preview = self.tb.build_session(self.segs, global_envelope=env, **self.options)
        np.testing.assert_allclose(preview[:, 0], expected, atol=1e-14)
        local = self.tb.build_session(self.segs, **self.options)
        self.assertGreater(np.max(np.abs(local[:, 0] - expected)), .25)
        for block in (253, 1003):
            self.tb.stream_session(self.segs, str(self.path), global_envelope=env,
                                   block=block, **self.options)
            pcm = read_wav(self.path) / 32767.
            np.testing.assert_allclose(pcm[:, 0], expected, atol=1/32767)

    def test_fixed_edges_keep_duration_as_session_grows_and_can_form_a_dip(self):
        for sh in B.TRAPEZOIDS:
            for a, b in ((.1, 1.), (1., .1)):
                env = dict(level=a, level2=b, shape=sh, attack_s=1., release_s=2.)
                short = B.session_gain(env, self.sr, 5*self.sr, 0, 5*self.sr)
                long = B.session_gain(env, self.sr, 13*self.sr, 0, 13*self.sr)
                np.testing.assert_array_equal(short[:self.sr], long[:self.sr])
                np.testing.assert_array_equal(short[-2*self.sr:], long[-2*self.sr:])
                np.testing.assert_allclose(short[[0,-1]], [b,b])
                np.testing.assert_allclose(long[self.sr:-2*self.sr], a)
                self.assertAlmostEqual(short[self.sr//2], np.sqrt(a*b))
        self.assertIn("1 + 10 + 2 s", B.session_caption(env, 13))
        with self.assertRaisesRegex(ValueError, "needs 3 s"):
            self.tb.stream_session([segment(2)], str(self.path), global_envelope=env,
                                   **self.options)
        self.assertFalse(self.path.exists())

    def test_custom_session_ratios_and_fixed_anchored_profiles(self):
        env = dict(level=.1, level2=1., shape="trapezoid smooth", timing="7/78/15")
        env = B.checked_envelope(env)
        g = B.session_gain(env, 100, 10001, 0, 10001)
        np.testing.assert_allclose(g[700:8501], .1)
        np.testing.assert_allclose(g[[350,9250]], np.sqrt(.1))
        for sh in set(B.LEVEL_SHAPES) - set(B.TRAPEZOIDS):
            for anchor, start in (("start",0), ("center",400), ("end",800)):
                env = dict(level=.1, level2=1., shape=sh, span_s=2., anchor=anchor)
                g = B.session_gain(env, 100, 1001, 0, 1001)
                expected = B.level_curve(.1, 1., sh, 201, np.arange(201))
                np.testing.assert_allclose(g[start:start+201], expected)
                np.testing.assert_allclose(g[:start], expected[0])
                np.testing.assert_allclose(g[start+201:], expected[-1])

    def test_short_segments_agree_on_exact_overlaps_and_length(self):
        s = [segment(2), segment(.125), segment(1)]
        rows = [self.tb._n(x["duration"]) for x in s]
        starts, joins, total = self.tb._timeline(rows, self.sr)
        self.assertEqual((starts, joins, total), ([0,7500,8000], [0,500,0], 12000))
        for env in (None, dict(level=.04,level2=.4,shape="ramp")):
            opts = dict(self.options, xfade=1, global_envelope=env)
            mem = self.tb.build_session(s, **opts)
            self.tb.stream_session(s, str(self.path), block=139, **opts)
            pcm = read_wav(self.path)
            self.assertEqual(len(pcm), total)
            np.testing.assert_allclose(pcm/32767, mem, atol=1/32767)

    def test_excerpt_starts_at_same_source_and_envelope_phase_as_full_session(self):
        # Asymmetric stereo and a loop incommensurate with the segment offset.
        t = np.arange(1303)/self.sr
        bed = np.column_stack((.3*np.sin(2*np.pi*90*t), .65*np.cos(2*np.pi*154*t)))
        opts = dict(self.options, music=bed, global_envelope=dict(
            level=.5, level2=.03, shape="trapezoid smooth", attack_s=2.2, release_s=1.))
        mem = self.tb.build_session(self.segs, **opts)
        offset, total = 6000, 24000
        self.tb.stream_session([self.segs[1]], str(self.path), block=173,
                               global_window=(offset,total), **opts)
        pcm = read_wav(self.path)/32767.
        np.testing.assert_allclose(pcm, mem[offset:offset+len(pcm)], atol=1/32767)

    def test_master_fade_and_headroom_use_active_envelope_only(self):
        # A dormant per-segment gain of 100 must not attenuate the real bed.
        s = [dict(x, global_level=100.) for x in self.segs]
        for env in (dict(level=.5), dict(level=.4,level2=.5,shape="trapezoid smooth")):
            self.tb.stream_session(s, str(self.path), block=137,
                                   **dict(self.options,fade=.25,global_envelope=env))
            pcm = read_wav(self.path)/32767.
            self.assertEqual(float(pcm[0,0]), 0.)
            self.assertLess(float(pcm[-1,0]), .001)
            self.assertAlmostEqual(float(pcm[len(pcm)//2,0]), env["level"], places=4)

    def test_session_envelope_affects_only_global_music(self):
        env = dict(level=.9, level2=.01, shape="ramp")
        s = [segment(2, tone_level=.3, tone_level2=.1, tone_shape="triangle")]
        without = self.tb.build_session(s, fade=0)
        np.testing.assert_array_equal(without, self.tb.build_session(s, fade=0, global_envelope=env))
        with_bed = self.tb.build_session(s, fade=0, music=self.bed, global_envelope=env)
        bed_only = self.tb.build_session([dict(s[0],tone_level=0,tone_level2=None)], fade=0,
                                         music=self.bed, global_envelope=env)
        np.testing.assert_allclose(with_bed-bed_only, without, atol=1e-14)


class EditorTests(unittest.TestCase):
    def test_switching_scope_is_reversible_and_replacement_drops_old_curve(self):
        app = object.__new__(B.BrainwaveStudio)
        tcl = tk.Tcl()
        def var(cls,v): return cls(master=tcl, value=v)
        app.global_db = var(tk.DoubleVar, -12)
        app.global_db2 = var(tk.DoubleVar, -34)
        app.global_shape = var(tk.StringVar,"trapezoid smooth")
        app.global_timing = var(tk.StringVar,"7/78/15")
        app.global_env = var(tk.BooleanVar,True)
        app.scope_var = var(tk.BooleanVar,False)
        app.global_target = var(tk.StringVar,"")
        app.global_lbl = var(tk.StringVar,"bed")
        app.status = var(tk.StringVar,"")
        app.global_music_path, app.global_music_level = "Global/bed.flac", .25
        app.global_music = object()
        app._selected_index, app._refresh_list = lambda: 1, Mock()
        app.segments = [segment(10),segment(10),segment(10)]
        app.SR = 4000
        app.tb = B.ToneToolbox(app.SR)
        app._session_time = lambda key: 2.
        original = [dict(x) for x in app.segments]
        env = dict(level=.32, level2=.01, shape="trapezoid smooth", attack_s=2, release_s=2)
        app._commit_session_envelope(env)
        self.assertEqual(app._session_window(1), (32000,104000))
        self.assertEqual(app.segments, original)
        self.assertEqual(app._global_music_dict()["scope"], "session")
        app.apply_global_level()
        self.assertIsNone(app._active_session_envelope())
        self.assertEqual(app.segments[0], original[0])
        self.assertEqual(app.segments[1]["global_timing"], "7/78/15")
        self.assertEqual(app._global_music_dict()["session_envelope"], env)
        app.scope_var.set(True)
        app.toggle_session_envelope()
        self.assertEqual(app._active_session_envelope(),env)
        app.apply_global_to_all()
        self.assertTrue(all(s["global_timing"] == "7/78/15" for s in app.segments))
        self.assertIsNone(app._active_session_envelope())
        app._restore_global(None, append=False)
        self.assertIsNone(app._global_music_dict())
        self.assertIsNone(app.session_envelope)
        self.assertTrue(all(s["global_timing"] == "7/78/15" for s in app.segments))

    def test_profile_refresh_uses_live_tcl_writes_without_toggling_again(self):
        tcl = tk.Tcl()
        on, shape = tk.BooleanVar(tcl, False), tk.StringVar(tcl, "ramp")
        ratio, duration = tk.StringVar(tcl, "7/78/15"), tk.DoubleVar(tcl, 10)
        value, dest = tk.DoubleVar(tcl,-32), tk.StringVar(tcl,"")
        picker = Mock()
        def refresh(*_):
            dest.set(B.profile_caption(on.get(),shape.get(),-12,value.get(),ratio.get(),duration.get()))
        B.watch_profile(picker,(on,shape,ratio,duration,value),refresh)
        on.set(True)
        for sh in ("triangle","gaussian","trapezoid","trapezoid smooth","ramp"):
            shape.set(sh)
            self.assertTrue(dest.get().startswith(sh+":"))
        shape.set("trapezoid smooth")
        ratio.set("10/60/30")
        self.assertIn("1 + 6 + 3 s", dest.get())
        value.set(-40)
        duration.set(20)
        self.assertIn("-40",dest.get())
        self.assertIn("2 + 12 + 6 s",dest.get())
        dest.set("stale")
        picker.bind.call_args.args[1](None)
        self.assertIn("trapezoid smooth",dest.get())

    def test_native_dropdown_updates_all_three_labels_while_its_popdown_owns_focus(self):
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("a graphical Tk display is required")
        self.addCleanup(root.destroy)
        errors = []
        root.report_callback_exception = lambda *exc: errors.append(exc)
        app = B.BrainwaveStudio(root)
        root.update()
        def walk(w):
            for child in w.winfo_children():
                yield child
                yield from walk(child)
        for on, sh, dest in [(app.lvl_env[k],app.lvl_shape[k],app.lvl_preview[k])
                             for k in ("tone","music")] + [
                              (app.global_env,app.global_shape,app.global_env_lbl)]:
            on.set(True)
            cb = next(w for w in walk(root) if isinstance(w,ttk.Combobox)
                      and str(w.cget("textvariable")) == str(sh))
            for choice in ("trapezoid","trapezoid smooth","gaussian"):
                root.tk.call("ttk::combobox::Post", str(cb))
                pop = root.tk.call("ttk::combobox::PopdownWindow", str(cb))
                root.tk.call("focus","-force", str(pop)+".f.l")
                cb.current(B.LEVEL_SHAPES.index(choice))
                root.tk.call("ttk::combobox::Unpost", str(cb))
                cb.event_generate("<<ComboboxSelected>>")
                root.update()
                self.assertTrue(dest.get().startswith(choice+":"), dest.get())
        self.assertFalse(errors, errors)


if __name__ == "__main__":
    unittest.main()
