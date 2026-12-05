"""Timing, rendering and preset editing for trapezoidal level envelopes."""
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tkinter as tk

import brainwave_studio as B


def db(x):
    return 20 * np.log10(x)


def segment(**changes):
    return dict(dict(mode="binaural", carrier=240, beat=0, duration=10), **changes)


class EnvelopeTests(unittest.TestCase):
    def test_exact_plateau_and_ends_on_every_ratio_even_with_inverted_levels(self):
        for shape in B.TRAPEZOIDS:
            for timing, (attack, _, release) in B.TRAPEZOID_TIMINGS.items():
                with self.subTest(shape=shape, timing=timing):
                    for first, second in [(1.0, .1), (.1, 1.0)]:
                        env = B.level_curve(first, second, shape, 10001, np.arange(10001), timing)
                        np.testing.assert_allclose(env[[0, -1]], second, atol=1e-14)
                        np.testing.assert_allclose(env[attack*100:(100-release)*100+1],
                                                   first, atol=1e-14)
                        np.testing.assert_allclose(db(env[[attack*50, -release*50-1]]), -10)
        np.testing.assert_allclose(B.level_curve(.4, .4, 'trapezoid smooth', 10, np.arange(10)), .4)

    def test_cosine_shoulders_differ_from_linear_and_meet_plateau_flat(self):
        # Quarter-way into a 2 s attack, on a 10 s segment.
        q = B.level_curve(1., .01, 'trapezoid', 10001, [500])
        smooth = B.level_curve(1., .01, 'trapezoid smooth', 10001, [500])
        self.assertAlmostEqual(float(db(q)[0]), -30.)
        self.assertAlmostEqual(float(db(smooth)[0]), -34.14213562, places=6)
        for t0 in [0., .2, .8, 1.]:
            eps = .00001
            left, right = B.shape_weight('trapezoid smooth', [t0-eps, t0+eps])
            self.assertLess(abs(right-left)/(2*eps), .001)

    def test_ratio_scales_with_duration_and_does_not_restart_at_block_boundaries(self):
        rng = np.random.default_rng(42)
        for dur, expected in [(10, [2,6,2]), (180, [36,108,36]), (.5, [.1,.3,.1])]:
            self.assertIn(' + '.join(f'{v:g}' for v in expected)+' s',
                          B.level_shape_text('trapezoid smooth', -12, -36, duration=dur))
        sg = segment(tone_level=.3, tone_level2=0., tone_shape='trapezoid smooth',
                     tone_timing='10/80/10')
        for n in (1, 2, 13, 36910):
            cuts = np.unique(np.r_[0, rng.integers(0,n,25), n])
            whole = B.segment_gain(sg, 'tone', 1., n)
            pieces = [B.segment_gain(sg, 'tone', 1., n, int(i), int(j-i)) for i,j in zip(cuts,cuts[1:])]
            np.testing.assert_array_equal(np.concatenate(pieces),whole)
            self.assertTrue(np.all(np.isfinite(whole)))

    def test_seg_round_trip_uses_separate_timings_and_ignores_stale_fields(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'sample.wav'; p.touch()
            sg = segment(tone_level2=.01, tone_shape='trapezoid smooth', tone_timing='10/80/10',
                         music=str(p), music_level2=.02, music_shape='trapezoid', music_timing='20/70/10',
                         global_level2=.03, global_shape='trapezoid smooth', global_timing='20/60/20')
            text = B.segments_to_text([B.validate_segment(sg)])
            loaded = B.validate_segment(B.parse_segments(text)[0])
            self.assertEqual(loaded['tone_timing'],'10/80/10')
            self.assertEqual(loaded['music_timing'],'20/70/10')
            self.assertNotIn('global_timing',text)
            self.assertEqual(loaded['global_shape'],'trapezoid smooth')
            removed = B.validate_segment(dict(sg, music=None, tone_level2=None, global_shape='gaussian'))
            self.assertFalse(any(k.endswith('_timing') for k in removed))
            with self.assertRaisesRegex(ValueError, 'timing'):
                B.validate_segment(dict(sg,tone_timing='20/60/10'))


class AudioTests(unittest.TestCase):
    def test_three_distinct_curves_survive_session_play_and_real_wav_export(self):
        # Separate pitches make it possible to measure the three faders in the mix.
        sr, duration = 8000, 10
        t = np.arange(sr)/sr
        def tone(f):
            v = np.sin(2*np.pi*f*t)
            return np.stack((v,v),axis=1)
        music, glob = tone(520), tone(760)
        tb = B.ToneToolbox(sr)
        sg = segment(tone_level=.2,tone_level2=.02,tone_shape='trapezoid smooth',
                     music='tone.wav',music_level=.2,music_level2=.02,music_shape='trapezoid',
                     music_timing='10/80/10',global_level=.2,global_level2=.02,
                     global_shape='trapezoid smooth',global_timing='20/70/10')
        with tempfile.TemporaryDirectory() as td, patch.object(B,'load_music',return_value=music):
            wav = Path(td)/'mix.wav'
            tb.stream_session([sg],str(wav),music=glob,fade=0,xfade=0,block=379)
            with wave.open(str(wav)) as f:
                self.assertEqual(f.getnframes(),duration*sr)
                audio = np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,2).astype(float)/32767.
            live = tb.build_session([sg],music=glob,fade=0,xfade=0)
        np.testing.assert_allclose(audio,live,atol=1.1/32767)
        def band(time, freq):
            n=int(.05*sr); start=round(time*sr)-n//2; w=np.hanning(n)
            return abs(np.dot(w*audio[start:start+n,0],np.exp(-2j*np.pi*freq*np.arange(n)/sr)))
        # t=0.5: 1/4 smooth attack vs 1/2 linear. At t=9.5 the global
        # asymmetric release has half the duration of the beat's release.
        for freq, expected in [(240,(-17.071,-17.071)),(520,(-10.,-10.)),(760,(-17.071,-10.))]:
            ref=band(5.,freq)
            np.testing.assert_allclose([db(band(x,freq)/ref) for x in (.5,9.5)], expected,atol=.06)
        # Single Play's engine must also forward the non-default timing.
        flat = tb.render('binaural',240,0,duration,fade=0,tone_level=0,music=music,music_level=.2)
        shaped = tb.render('binaural',240,0,duration,fade=0,tone_level=0,music=music,music_level=.2,
                           music_level2=.02,music_shape='trapezoid smooth',music_timing='10/80/10')
        # In the middle of a 1 s attack the gain is halfway in dB; by 1.5 s it has settled.
        ix=np.array([sr//2+2,3*sr//2+2])
        np.testing.assert_allclose(db(shaped[ix,0]/flat[ix,0]),[-10,0],atol=.03)


class PanelTests(unittest.TestCase):
    def test_timing_selector_only_appears_for_an_enabled_trapezoid(self):
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest('a graphical Tk display is required')
        self.addCleanup(root.destroy)
        on = tk.BooleanVar(master=root, value=False)
        shape = tk.StringVar(master=root, value='trapezoid smooth')
        timing = tk.StringVar(master=root, value=B.DEFAULT_TIMING)
        stack, combo = B.BrainwaveStudio._shape_picker(root, on, shape, timing)
        row, = [child for child in stack.winfo_children() if child is not combo]
        self.assertIn('trapezoid smooth', combo['values'])
        self.assertFalse(row.winfo_manager())
        on.set(True)
        self.assertEqual(row.winfo_manager(), 'pack')
        shape.set('gaussian')
        self.assertFalse(row.winfo_manager())
        shape.set('trapezoid')
        self.assertEqual(row.winfo_manager(), 'pack')
        on.set(False)
        self.assertFalse(row.winfo_manager())

    def test_load_apply_change_only_timing_and_single_export(self):
        # Exercise the real segment/editor logic with display-independent Tcl variables.
        root=tk.Tcl()
        def var(cls,v):return cls(master=root,value=v)
        app=object.__new__(B.BrainwaveStudio)
        app.lvl_env={'tone':var(tk.BooleanVar,False),'music':var(tk.BooleanVar,False)}
        app.lvl_db2={w:var(tk.DoubleVar,-30) for w in app.lvl_env}
        app.lvl_shape={w:var(tk.StringVar,'ramp') for w in app.lvl_env}
        app.lvl_timing={w:var(tk.StringVar,B.DEFAULT_TIMING) for w in app.lvl_env}
        target=segment(tone_level2=.1,tone_shape='trapezoid smooth',tone_timing='10/80/10')
        app._load_level_pair('tone',target)
        self.assertEqual(app._render_pairs()['tone_timing'],'10/80/10')
        app._load_level_pair('tone',segment())
        self.assertNotIn('tone_timing',app._render_pairs())
        self.assertEqual(app.lvl_timing['tone'].get(),B.DEFAULT_TIMING)
        app.segments=[target,segment(duration=180)]
        app.global_db=var(tk.DoubleVar,-12);app.global_db2=var(tk.DoubleVar,-36)
        app.global_music_level=.25;app.global_music=object();app.global_music_path='bed.wav'
        app.global_env=var(tk.BooleanVar,True);app.global_shape=var(tk.StringVar,'trapezoid smooth')
        app.global_timing=var(tk.StringVar,'10/80/10');app.global_target=var(tk.StringVar,'')
        app.status=var(tk.StringVar,'');app.global_lbl=var(tk.StringVar,'')
        app._selected_index=lambda:0;app._refresh_list=lambda **kwargs:None
        app.apply_global_to_all()
        app.global_timing.set('20/70/10');app.apply_global_level()
        self.assertEqual([x['global_timing'] for x in app.segments],['20/70/10','10/80/10'])
        app._show_global_target()
        self.assertEqual(app.global_timing.get(),'20/70/10')
        app.mode=var(tk.StringVar,'binaural');app.carrier=var(tk.DoubleVar,240)
        app._current_segment=lambda:segment()
        with patch.object(B.filedialog,'asksaveasfilename',return_value='picked.wav'), \
             patch.object(B,'preset_dir',return_value='.'),patch.object(app,'_start_stream_job') as export:
            app.save()
        self.assertEqual(export.call_args.args[0][0]['global_timing'],'20/70/10')
        app.clear_global_music()
        self.assertFalse(any('global_timing' in sg for sg in app.segments))


if __name__ == '__main__':
    unittest.main()
