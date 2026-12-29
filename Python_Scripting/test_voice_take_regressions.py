"""Preset replay, unseen sentences and production-take selection without model downloads."""
import ast
import contextlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from probe_texts import (audio_selection_texts, final_check_texts, holdout_texts,
                         probe_texts, supported)
from test_clonage_regressions import extract_functions
from text_alignment import script_prose, spoken_text
from voice_comparator import audio_holdouts, unseen_sentence
from voice_takes import VoiceTakeSelector
import xtts_settings

HERE = Path(__file__).parent
GEN = 'guided_meditation_generator_v23.py'


def studio_callback(name, namespace):
    tree = ast.parse((HERE / 'xtts_studio.py').read_text(encoding='utf8'))
    tab = next(n for n in tree.body if getattr(n, 'name', '') == 'tab_generator')
    callback = next(n for n in tab.body if getattr(n, 'name', '') == name)
    exec(compile(ast.Module(body=[callback], type_ignores=[]), str(HERE / 'xtts_studio.py'), 'exec'),
         namespace)
    return namespace[name]


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.parse = extract_functions(GEN, {'parse_audio_files'}, dict(os=os))['parse_audio_files']

    def file(self, path):
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        return str(p)

    def test_roles_override_folder_names_and_keep_order_and_slot_numbers(self):
        first = self.file('Desktop/speaker_1_curated.wav')
        second = self.file('Ambient_Musics/another take.wav')
        bed = self.file('plain/rain.wav')
        bell = self.file('Voices_Cloning/bell.wav')
        other = self.file('recordings/third voice.wav')
        roles = self.parse(['--voice', '1', first, second, '--sound', bell, '--voice', '3', other,
                            '--ambient', bed])
        self.assertEqual(roles, ([[first, second], [], [other]], bed, [bell]))

    def test_unreadable_reference_cannot_be_dropped_from_a_group(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse(['--voice', '1', self.file('ref.wav'), str(self.root / 'missing.wav')])

    def test_legacy_positional_command(self):
        a, b, bed = (self.file(f) for f in ('Voices_Cloning/a.wav', 'Voices_Cloning/b.wav',
                                           'Ambient_Musics/rain.wav'))
        self.assertEqual(self.parse([a, '--', b, bed]), ([[a], [b]], bed, []))

    def test_generator_gui_builds_the_same_explicit_roles_as_the_parser(self):
        first, bed, bell = (self.file(f) for f in ('a voice.wav', 'outside/rain.wav',
                                                  'Voices_Cloning/bell.wav'))
        var = lambda value: Mock(get=lambda: value)
        dispatch = Mock()
        run = studio_callback('lancer', dict(
            editor=Mock(get=lambda *a: ''), v_script=var('s.txt'), v_output=var('x.wav'),
            voice_rows_gen=[(None, var(''), None), (None, var(first), None)],
            music_rows_gen=[(None, var(bell), None)], v_ambient=var(bed), v_voice_takes=var('3'),
            v_gen_match=var(False), v_gen_strength=var('100'),
            v_gen_mp3_bitrate=var('192'), v_gen_mp3_mode=var('cbr'), v_gen_format=var('wav'),
            output_with_extension=lambda name, fmt: (name, None), split_paths=lambda s: [s] if s else [],
            sys=SimpleNamespace(executable='python'), os=os, SCRIPTS_DIR=str(HERE),
            console=None, run_cmd=dispatch))
        run(None)
        cmd = dispatch.call_args.args[0]
        self.assertEqual(cmd[2:4], ['s.txt', 'x.wav'])
        self.assertEqual(self.parse(cmd[4:cmd.index('--voice-takes')]), ([[], [first]], bed, [bell]))
        self.assertEqual(cmd[cmd.index('--voice-takes') + 1], '3')

    def test_explicit_cli_passes_slot_and_take_count_to_synthesis(self):
        import sys
        prompt = self.root / 'prompt.txt'
        prompt.write_text('[2, FR] Bonjour.', encoding='utf8')
        ref = self.file('Desktop/ref.wav')
        calls = Mock()
        def stop(code):
            raise SystemExit(code)
        ns = dict(sys=sys, os=SimpleNamespace(path=os.path, _exit=stop),
                  parse_audio_files=self.parse, resolve_output_path=lambda path: path,
                  generate_meditation=calls)
        main = extract_functions(GEN, {'main'}, ns)['main']
        argv = ['gen', str(prompt), 'out.wav', '--voice', '2', ref, '--voice-takes=3']
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            main()
        self.assertEqual(calls.call_args.args[2], [[], [ref]])
        self.assertEqual(calls.call_args.kwargs['voice_takes'], 3)

    def test_missing_preset_refs_are_relocated_as_a_group_or_insertion_is_cancelled(self):
        source = self.file('sessions/first take.wav')
        moved = self.file('sessions/second take.wav')
        field = Mock(get=lambda: '')
        chooser = Mock(return_value='')
        ns = dict(os=os, voice_rows_gen=[(None, field, None)], split_paths=lambda s: [],
                  filedialog=SimpleNamespace(askopenfilename=chooser), f=None,
                  _ensure_dir=lambda d: d, DIR_VOICES=self.tmp.name, _status=Mock())
        entry = dict(xtts='{1,42}', references=[source, '/old/second take.wav'])
        restore = studio_callback('_restore_preset_refs', ns)
        self.assertFalse(restore(entry))
        field.set.assert_not_called()
        chooser.return_value = moved
        self.assertTrue(restore(entry))
        field.set.assert_called_once_with(source + ' ; ' + moved)
        insert = Mock()
        ns.update(VP=SimpleNamespace(get=lambda name: entry), v_preset=Mock(), _insert=insert,
                  _restore_preset_refs=lambda entry: False)
        studio_callback('_insert_preset', ns)()
        insert.assert_not_called()


class TextTests(unittest.TestCase):
    def test_marks_and_terminal_punctuation_match_generator_input(self):
        clean = extract_functions(GEN, {'clean_text'}, {})['clean_text']
        text = '  Dé{-2}tends-toi.  Puis [p:+2]respire doucement !  '
        self.assertEqual(spoken_text(text), 'Détends-toi. Puis respire doucement')
        self.assertEqual(clean(text), spoken_text(text))
        self.assertEqual(spoken_text(script_prose('Dé{F#4}tends-toi. # note')), 'Détends-toi')
        with self.assertRaises(ValueError):
            unseen_sentence('fr', text, [], explicit='Détends-toi. Puis respire doucement.')

    def test_short_test_files_contain_only_spoken_words(self):
        from xtts_optimize import read_text
        from voice_comparator import clean_text
        script = ('# Mo - pitch and SNR\nambient_volume=-10\n{1, 60}\n'
                  '[1, FR, 1, 0] Salut Stéphane. [pause=1s] Tu viens ? # notes\n')
        with tempfile.TemporaryDirectory() as temp:
            prompt = Path(temp) / 'short.txt'
            prompt.write_text(script, encoding='utf-8-sig')
            self.assertEqual(read_text(SimpleNamespace(text_file=str(prompt), text=None)),
                             'Salut Stéphane. Tu viens ?')
        self.assertEqual(clean_text(script, 'fr'), script_prose(script))

    def test_fidelity_uses_separate_sentences_in_each_supported_language(self):
        for lang in supported():
            with self.subTest(lang=lang):
                history = probe_texts(lang, 5) + holdout_texts(lang, 3)
                selected = audio_holdouts(lang, 'Fit.', explicit=history[0], count=3,
                                          fidelity=True, excluded=history)
                self.assertEqual(selected, audio_selection_texts(lang))
                self.assertTrue(set(selected).isdisjoint(history + final_check_texts(lang)))

    def test_custom_sentences_exclude_the_same_spoken_input_with_different_punctuation(self):
        with tempfile.TemporaryDirectory() as temp:
            textfile = Path(temp) / 'custom.txt'
            textfile.write_text('Dé{-2}tends-toi !\nJ’écoute cette nouvelle phrase.\n', encoding='utf8')
            selected = audio_holdouts('fr', 'Fit.', count=3, fidelity=True,
                                      text_file=str(textfile), excluded=['Détends-toi.'])
            self.assertEqual(selected[0], 'J’écoute cette nouvelle phrase.')


def recognition(**updates):
    return dict(dict(text='bonjour', detected='fr', score=.9, wer=0.), **updates)


class TakeTests(unittest.TestCase):
    def run_takes(self, rows, seed=0):
        chooser = VoiceTakeSelector(len(rows))
        draw = Mock(side_effect=lambda n: ('take', n))
        with patch.object(chooser, '_ready'), patch.object(chooser, '_target'), \
             patch.object(chooser, '_measure', side_effect=rows), \
             contextlib.redirect_stdout(io.StringIO()):
            take = chooser.choose(draw, (), 'bonjour', 'FR', seed)
        return take[1], [c.args[0] for c in draw.call_args_list]

    def test_selects_strongest_eligible_against_original_preset(self):
        winner, draws = self.run_takes([(.50, recognition()), (.70, recognition(wer=.1)),
                                          (.528, recognition()), (.531, recognition())], seed=0xffffffff)
        self.assertEqual(draws, [0xffffffff, 0, 1, 2])
        self.assertEqual(winner, 2)

    def test_worse_asr_wrong_language_empty_text_and_small_gains_keep_original(self):
        winner, _ = self.run_takes([(.5, recognition()), (.70, recognition(score=.8)),
                                     (.9, recognition(detected='en')), (.8, recognition(text='')),
                                     (.519, recognition())])
        self.assertEqual(winner, 0)

    def test_one_failed_challenger_preserves_other_takes(self):
        self.assertEqual(self.run_takes([(.50, recognition()), OSError('bad file'),
                                        (.65, recognition())])[0], 2)

    def test_failed_baseline_score_or_missing_models_keep_audio(self):
        self.assertEqual(self.run_takes([ValueError('no baseline score'), (.9, recognition())]),
                         (0, [0]))
        chooser = VoiceTakeSelector(3)
        with patch.object(chooser, '_ready', side_effect=ImportError('no ASR')) as load, \
             contextlib.redirect_stdout(io.StringIO()):
            for text in ('phrase 1', 'phrase 2'):
                self.assertEqual(chooser.choose(lambda n: n, (), text, 'fr', 42), 42)
            load.assert_called_once()

    def test_scorers_consume_the_same_export_and_reference_vectors_are_reused(self):
        import wave
        import numpy as np
        class Audio:
            def export(self, handle, format):
                with wave.open(handle, 'wb') as out:
                    out.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    out.writeframes(b'\x00\x10' * 1600)
        chooser = VoiceTakeSelector(2)
        chooser.encoder = Mock()
        chooser.encoder.embed.side_effect = lambda path: np.array([1., 0.]) if path == 'first' else np.array([0., 1.])
        chooser.encoder.cosine.return_value = .55
        chooser.recogniser = Mock()
        chooser.recogniser.score.return_value = recognition()
        key = (('first', 1, 10), ('second', 2, 20))
        target = chooser._target(key)
        self.assertIs(chooser._target(key), target)
        np.testing.assert_allclose(target, [.5, .5])
        self.assertEqual(chooser.encoder.embed.call_count, 2)
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'scored.wav')
            identity, asr = chooser._measure(Audio(), path, target, 'bonjour', 'fr')
            self.assertEqual((identity, asr['wer']), (.55, 0.))
            chooser.encoder.embed.assert_called_with(path)
            chooser.recogniser.score.assert_called_once_with(path, lang='fr', target_text='bonjour')
            with wave.open(path) as saved:
                self.assertEqual(saved.getnframes(), 1600)

    def test_sentence_renderer_reuses_latents_and_scores_the_processed_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'voice.wav'
            path.touch()
            xc = Mock()
            xc.compute_latents.return_value = ('style', 'speaker')
            reader = SimpleNamespace(from_wav=lambda _: ('raw', xc.generate.call_args.kwargs['seed']))
            choose = VoiceTakeSelector(2)
            measured = []
            def score(audio, *args):
                measured.append(audio)
                return .5 if audio[1] == 42 else .6, recognition()
            ns = extract_functions(GEN, {'generate_sentence_audio'}, dict(
                os=os, _XC=xc, _LAT_CACHE={}, _TG=type('TG', (), {'guarded': staticmethod(lambda render, text, speed, seed, retries=0: render(seed))}), TAKE_GUARD_RETRIES=3, AudioSegment=reader,
                render_voice_chain=lambda raw, cfg, xp: ('after effects', raw[1])))
            xp = xtts_settings.generator_params(xtts_settings.format_block(dict(seed=42)), {})
            tts = {1: SimpleNamespace(synthesizer=SimpleNamespace(tts_model=object()))}
            args = ('bonjour', 1, [[str(path)]], tts, {'language': 'fr'}, xp, str(path.parent/'raw.wav'))
            with patch.object(choose, '_ready'), patch.object(choose, '_target'), \
                 patch.object(choose, '_measure', side_effect=score), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['generate_sentence_audio'](*args, take_selector=choose),
                                 ('after effects', 43))
                xp['do_sample'] = 0
                self.assertEqual(ns['generate_sentence_audio'](*args, take_selector=choose),
                                 ('after effects', 42))
            self.assertEqual(measured, [('after effects', 42), ('after effects', 43)])
            self.assertEqual(xc.compute_latents.call_count, 1)


if __name__ == '__main__':
    unittest.main()
