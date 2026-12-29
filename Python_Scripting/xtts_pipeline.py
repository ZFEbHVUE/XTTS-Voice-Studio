#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xtts_pipeline.py — one-shot pipeline: curation -> analysis -> optimisation ->
closed-loop tone fit, for one or several voices, each with its own language.

Runs the existing validated tools as subprocesses (no logic duplicated) and
parses their outputs, exactly like the GUI hand-offs do:

  1. curate_reference.py   raw ref        -> <ref>_curated.wav
  2. voice_analyser.py     curated        -> {} priors + [] neutral
  3. xtts_optimize.py      {} priors      -> {} winner (RSM: seed screen +
                                             least-squares temp surface)
  4. voice_comparator.py   {} winner + [] -> [] fitted (A-weighted LS, auto-text)
                                          -> <ref>_pipeline_clone.wav to LISTEN to

Final output: the numbered {} and [] blocks per voice, ready to paste into the
generator prompt. The scores are proxies — ALWAYS listen to the clone before
generating the full meditation.

Usage:
  python xtts_pipeline.py --voice lea.wav FR --voice john.wav EN \\
      [--seeds "0 42 100 180 200"] [--budget 60] [--keep-seconds 45] \\
      [--no-curate] [--no-auto-text] [--start-num 1] [--device cuda]

Several clips of one speaker make one voice: the files, then the language.
  python xtts_pipeline.py --voice lea_1.wav lea_2.wav lea_3.wav FR
XTTS gets them as separate references (one speaker embedding each, averaged;
the GPT conditioning reads them end to end), and the optimiser's C4 stage
tries subsets of them. Curation scores all the clips together and keeps
--keep-seconds in all, one <clip>_curated.wav per clip. The analyser and the
tone fit read the clips joined in one file, <first clip>_clips.wav.
"""


# Windows consoles default to cp1252 and raise UnicodeEncodeError on any
# non-ASCII character in output — a run that computed correctly then died on a
# print. Force UTF-8 where the interpreter allows it.
try:
    import sys as _sys
    if hasattr(_sys.stdout, 'reconfigure'):
        _sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        _sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import os
import re
import sys
import argparse
import json
import math
import shlex
import tempfile
import time
from xtts_settings import parse_block, validate
from reference_checks import reference_notes
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

LANGS = {'FR','EN','ES','DE','IT','PT','PL','TR','RU','NL','CS','AR','ZH-CN','HU','KO','JA','HI'}

RE_XTTS  = re.compile(r'^\s*(\{\s*\d[^}]*\})\s*$', re.M)   # "  {1, 42, ...}"
RE_AUDIO = re.compile(r'^\s*(\[\s*\d[^\]]*\])\s*$', re.M)  # "  [1, FR, ...]"
RE_NEXT  = re.compile(r'Next \[\]\s*:\s*(\[[^\]]*\])')
RE_FIT   = re.compile(r'^\[\*\] Fit input: (\{.*\})\s*$', re.M)
# The comparator's line when its --optimise-audio search fails (the tone fit is kept).
AUDIO_SEARCH_FAILED = '[!] Audio search failed:'
RE_AUDIO_REPORT = re.compile(r'^\[\*\] Audio-search report: (.+?)\s*$', re.M)
RE_TIMBRE = re.compile(r'^\[\*\] Timbre: (\{.*\})\s*$', re.M)
EQ_WEIGHTINGS = ('a', 'voice', 'blend')


def _audio_report(output):
    """Path of the audio-search JSON a comparator run wrote, or None."""
    match = RE_AUDIO_REPORT.search(output)
    return match.group(1) if match else None


def _timbre_json(output):
    """The comparator's `[*] Timbre: {...}` line as a dict, or None."""
    match = RE_TIMBRE.search(output or '')
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
        return data if isinstance(data, dict) and 'terms' in data else None
    except ValueError:
        return None


def _timbre_recap(t):
    """One line for the recap: the timbre score and what costs most."""
    try:
        names = {'pitch': ('pitch', 'st'), 'brightness': ('brightness', 'Hz'), 'hnr': ('HNR', 'dB')}
        big = t['largest']
        label, unit = names[big]
        stages = ' | '.join(f"{k} {v:.2f}" for k, v in (t.get('stages') or {}).items()
                            if v is not None)
        return (f"Timbre score {t['score']:.2f} ({stages}); largest cost: {label} "
                f"{t['gaps'][big]:+.1f} {unit} ({t['terms'][big]:.2f} of {t['distance']:.2f})")
    except (KeyError, TypeError, ValueError):
        return None


def _read_json(path):
    """A report the comparator wrote, or None. Never raises: the preset is
    written from whatever could be read."""
    try:
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _ml(text, width=140):
    """One line, cut: a sentence of a few hundred characters is not a comment."""
    text = ' '.join(str(text or '').split())
    return text if len(text) <= width else text[:width - 3] + '...'


def _preset_info(args, r):
    """Sections written under the two blocks of a preset: how this result came
    about. Everything here is commentary; losing it costs nothing, so each part
    is built from what exists and skipped when it does not."""
    info = {}
    opt = r.get('opt') or {}
    sd = opt.get('score_definition') or {}
    run = [f"pipeline, voice {r['n']} [{r['lang']}], {time.strftime('%Y-%m-%d %H:%M')}",
           f"seeds {args.seeds} | budget {args.budget} | probe texts {args.probe_texts} | "
           f"objective {sd.get('objective', args.objective)} | "
           f"w_accent {sd.get('w_accent', args.w_accent)} | "
           f"w_identity {sd.get('w_identity', args.w_identity)}",
           f"conditioning search: gpt_cond_len {args.gpt_cond_lens} | chunks {args.gpt_chunks} | "
           f"budget {args.cond_budget} | max_ref_len {args.max_ref_len}"]
    gens = opt.get('generations')
    if gens:
        run.append('XTTS generations: ' + ' | '.join(f"{k} {v}" for k, v in gens.items()))
    if r.get('cut'):
        run.append('[!] stages cut short by the budget: ' + ', '.join(r['cut']))
    info['Run'] = run
    if r.get('prosody_file'):
        info['Matched listening copy'] = [
            r['prosody_file'], 'Separate post-process; the blocks and the scores describe the original fit.',
            'For new sentences, enable Match prosody in Generator (voice profile only).']

    cur = r.get('curation') or {}
    if r.get('clips'):
        kept = cur.get('clips') or r['clips']
        info['Curation'] = ([f"clips     : {len(r['clips'])} of one speaker: "
                             + ', '.join(os.path.basename(x) for x in r['clips'])]
                            + ([f"curated   : {len(kept)} kept: "
                                + ', '.join(os.path.basename(x) for x in kept)
                                + f"  ({cur.get('status', '?')})"]
                               if cur.get('clips') else [f"curation  : {cur.get('status', '?')}"])
                            + [f"joined    : {r.get('target')}  (analysis and tone fit; "
                               f"XTTS gets the clips)"])
    else:
        info['Curation'] = [f"reference : {r['ref']}",
                            f"curated   : {cur.get('file') or r['ref']}  ({cur.get('status', '?')})"]

    start = [f"{{}} prior : {r.get('xtts_prior')}", f"[] prior : {r.get('audio_prior')}"]
    info['Starting point (analyser priors)'] = [x for x in start if 'None' not in x]

    cond = []
    refs = opt.get('selected_refs') or r.get('references') or []
    if refs:
        cond.append(f"{len(refs)} reference file(s) cloned from: "
                    + ', '.join(os.path.basename(x) for x in refs))
    c = r.get('confirmation')
    if c and c.get('finalists'):
        gain = max(f['mean'] for f in c['finalists']) - c['base_mean']
        verdict = f"adopted {c.get('winner')}" if c.get('adopted') else f"kept the base {c.get('base')}"
        cond.append(f"confirmation on seeds {' '.join(str(x) for x in c['seeds'])}: {verdict} "
                    f"(best candidate {gain:+.3f} over the base, bar {c['bar']:.3f})")
    if opt.get('passage_comparison'):
        from reference_passages import summary
        cond.append(summary(opt['passage_comparison']))
    if cond:
        info['Conditioning'] = cond

    fit = r.get('fit') or {}
    tone = [f"EQ weighting '{r.get('weighting_used', r.get('weighting'))}'"]
    if args.target_dbfs is not None:
        tone.append(f"volume computed for a {args.target_dbfs:g} dBFS target")
    if fit.get('text'):
        tone.append(f"fitted sentence: {_ml(fit['text'])}")
    if fit.get('interval'):
        tone.append('fitted on the reference from %.2f s to %.2f s' % tuple(fit['interval']))
    if args.fit_identity:
        tone.append('--fit-identity: post-processing also searched for ECAPA identity')
    info['Tone fit'] = tone

    if args.optimise_audio == 'none':
        info['Audio search'] = ['off (--optimise-audio none): the [] is the tone fit']
    else:
        import audio_parameter_search as APS
        rep = _read_json(r['report']) if r.get('report') else None
        name = (rep or {}).get('objective') or APS.report_objective(
            getattr(args, 'audio_objective', 'identity'), args.objective)
        fidelity = name == APS.FIDELITY
        lines = [f"method {args.optimise_audio} | budget {args.optimise_budget} | "
                 + ('speed, pan and limiter searched too' if args.search_all_fields
                    else 'speed, pan and limiter held'),
                 APS.objective_line(name)]
        if rep is None:
            lines.append('no report read: ' + (r['report'] or 'none written'))
        elif rep.get('error'):
            lines.append(f"FAILED: {_ml(rep['error'])}; the [] is the tone fit")
        else:
            verdict = 'adopted' if rep.get('adopted') else 'rejected, the tone fit is kept'
            lines.append(f"result: {verdict}")
            if rep.get('baseline_score') is not None and rep.get('best_score') is not None:
                lines.append(f"fit sentence {APS.score_label(name)} "
                             f"{rep['baseline_score']:.4f} -> {rep['best_score']:.4f}")
            if rep.get('adoption_tolerance') is not None:
                lines.append(f"bar on {'three paired' if fidelity else 'two other'} sentences: {rep['adoption_tolerance']:.4f} "
                             '(heuristic threshold, not a statistical confidence interval)')
            lines.extend(APS.zero_review(rep))
            if rep.get('expression_ranking'):
                ex = rep['expression_ranking']
                lines.append(f"Extended ranking: prosody={ex['prosody']}, WeSpeaker={ex['wespeaker']}")
            if APS.stop_line(rep):
                lines.append(APS.stop_line(rep))
        if r.get('report'):
            lines.append(f"report: {r['report']}")
        info['Audio search'] = lines
    if opt.get('expression'):
        from voice_expression import line
        ex = opt['expression']
        info['Voice expression'] = [f"{ex['source']}: {line(item)}" for item in ex['measurements']]
    if opt.get('model_dir'):
        info['Run'].append("XTTS model: " + opt['model_dir'])
    if opt.get('joint_sampling'):
        joint = opt['joint_sampling']
        info['Joint XTTS sampling'] = [f"{joint.get('method')}: {joint.get('screened')} candidates",
                                      joint.get('reason', '')]

    if r.get('timbre'):
        # One section of the commentary: a line that is JSON but not a timbre
        # must not cost the others.
        try:
            import voice_presets as VP
            info['Timbre'] = VP.explain_timbre(r['timbre'])
        except Exception:
            pass

    unseen = r.get('unseen') or []
    if unseen:
        rows = []
        for k, d in enumerate(unseen, 1):
            wer = '' if d.get('wer') is None else f" | WER {d['wer']:.2f}"
            rows.append(f"H{k}: accent {d['accent']:.3f} | identity {d['identity']:.3f} | "
                        f"score {d['score']:.3f}{wer} | {_ml(d.get('text'), 90)}")
        for a in r.get('alerts') or []:
            rows.append(f"[!] sentence {a.get('sentence')}: {a.get('reason')}: listen to it")
        info['Unseen sentences (hold-out)'] = rows

    files = [f"clone to listen to : {r['clone']}"]
    files += [f"unseen render      : {u['wav']} (raw XTTS, before the [])"
              for u in unseen if u.get('wav')]
    info['Files'] = files
    return info


def _alt_info(args, r, alt, main_name):
    """The sections of an alternative preset: same clone, same fitted material,
    another EQ weighting and its own audio-search report."""
    try:
        info = _preset_info(args, dict(r, weighting_used=alt['weighting'],
                                       clone=alt['clone'], report=alt.get('report'),
                                       timbre=alt.get('timbre')))
        info['Run'].append(f"alternative to '{main_name}' (EQ weighting '{r['weighting']}'): "
                           f"same clone, tone fit repeated")
        return info
    except Exception:
        return None


def eq_weightings(text):
    """'a', 'blend', or several such as 'a+blend' / 'a,blend': the first one
    gives the preset, each further one another tone fit of the same clone."""
    items = [w for w in re.split(r'[+,\s]+', str(text).strip()) if w]
    if not items or any(w not in EQ_WEIGHTINGS for w in items) or len(set(items)) < len(items):
        raise argparse.ArgumentTypeError(
            "one or more of a, voice, blend without repeats, e.g. a+blend")
    return items


def run_stream(cmd, tag):
    """Run a tool, stream its output live (so the GUI console shows progress),
    return (returncode, full_output)."""
    print(f"\n{'='*70}\n  [{tag}] {os.path.basename(cmd[1])}\n{'='*70}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1,
                            env=dict(os.environ, PYTHONUNBUFFERED='1'))
    lines = []
    for line in proc.stdout:
        print(line, end='', flush=True)
        lines.append(line)
    proc.wait()
    return proc.returncode, ''.join(lines)


def renumber(block, n):
    """Set the leading voice number of a {}/[] block to n."""
    return re.sub(r'^([\{\[])\s*\d+', lambda m: m.group(1) + str(n), block.strip())


def set_lang(audio_block, lang):
    """Force the language field (2nd slot) of an [] block."""
    return re.sub(r'^(\[\s*\d+\s*,\s*)[A-Za-z-]+', lambda m: m.group(1) + lang, audio_block.strip())



def _free_name(path):
    """First unused name in the <stem>_2, _3 ... series.

    Underscore, not "(2)": a parenthesised name has to be quoted on every
    command line and trips the path splitting elsewhere in the project, and
    these files are handled by hand far more often than presets are.
    """
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(f"{stem}_{n}{ext}"):
        n += 1
    return f"{stem}_{n}{ext}"


def _voice_spec(values):
    """(files, LANG) from one --voice: one or more files, then the language."""
    if len(values) < 2:
        raise ValueError("--voice needs at least one file and a language")
    *files, lang = values
    if lang.upper() not in LANGS:
        raise ValueError(f"--voice {' '.join(values)}: the language comes last "
                         f"('{lang}' is not one of {', '.join(sorted(LANGS))})")
    if len(set(map(os.path.abspath, files))) != len(files):
        raise ValueError(f"--voice {' '.join(values)}: the same file is given twice")
    return files, lang.upper()


JOIN_GAP_S = 0.2   # same as search_plan.JOIN_GAP_S, which plans with it


def join_clips(paths, out_path, gap=JOIN_GAP_S):
    """Write the clips of one voice end to end, mono, at the first clip's rate,
    with a short silence between them. This is what the analyser and the tone
    fit read; XTTS gets the clips themselves. It also concatenates them, for the
    GPT conditioning, so the analysis sees the same material."""
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    parts, rate = [], None
    for path in paths:
        y, sr = sf.read(path, dtype='float32', always_2d=True)
        y = y.mean(axis=1)
        if rate is None:
            rate = sr
        elif sr != rate:
            g = gcd(int(sr), int(rate))
            y = resample_poly(y, rate // g, sr // g).astype(np.float32)
        if parts:
            parts.append(np.zeros(int(round(gap * rate)), dtype=np.float32))
        parts.append(y)
    out = np.concatenate(parts)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sf.write(out_path, out, rate)
    return out_path


def _match_output(result):
    """Keep the original tone fits, scores and reusable parameter blocks intact."""
    from prosody_match import reference_profile, match_file
    interval = (result.get('fit') or {}).get('interval')
    references = [result['target']] if interval else result['references']
    try:
        profile = reference_profile(references, interval)
    except Exception as exc:
        print(f"[!] Prosody reference unavailable; kept the original fits: {exc}")
        return
    for row in [result, *result.get('alternatives', [])]:
        try:
            report = match_file(row['clone'], references, same_words=bool(interval),
                                interval=interval, profile=profile)
            row['prosody_file'] = report['output']
        except Exception as exc:
            print(f"[!] Prosody skipped for {row['clone']}; original preserved: {exc}")


def main():
    # allow_abbrev=False: --fidelity decides what the user chose by reading the
    # option names on the command line. An abbreviation ('--obj identity') would
    # be parsed as a choice yet not recognised as one, and the profile would
    # then overwrite it. A shortened name is now an error, not a silent override.
    p = argparse.ArgumentParser(description='One-shot XTTS voice pipeline (curate -> analyse -> optimise -> fit)',
                                allow_abbrev=False)
    p.add_argument('--voice', nargs='+', action='append', metavar='WAV',
                   required=True,
                   help='WAV [WAV ...] LANG: one voice, from one reference or several clips '
                        'of the same speaker, then its language; repeat for more voices')
    p.add_argument('--start-num', type=int, default=1, help='First voice number (default: 1)')
    p.add_argument('--seeds', default='0 42 100 180 200',
                   help='Seeds screened by the optimiser (default: "0 42 100 180 200")')
    p.add_argument('--budget', type=int, default=60, help='Optimiser generation budget (default: 60)')
    p.add_argument('--objective', choices=['identity', 'timbre', 'both'],
                   default='identity',
                   help="What the optimiser's second term measures: ECAPA "
                        "identity (default), timbre closeness (pitch, "
                        "brightness, HNR), or both. With --optimise-audio it is "
                        "also what the [] search maximises.")
    p.add_argument('--gpt-cond-lens', default='20 30',
                   help="Optimiser: candidate gpt_cond_len values in seconds "
                        "(default: '20 30'). The GPT conditioning carries prosody "
                        "and ACCENT, and neither score hears a regional accent "
                        "(Whisper rates Quebec French as fluent French, ECAPA "
                        "ignores it): left free to go down to 6 s, the search "
                        "picked 6 s on a Paris-French voice and the clone came "
                        "out Canadian. Short values are only for references "
                        "too short to supply more.")
    p.add_argument('--cond-budget', type=int, default=34)
    p.add_argument('--gpt-chunks', default='4 6 8 10')
    p.add_argument('--compare-passages', action='store_true',
                   help='Compare two or three passages from a single reference and their group '
                        '(two search sentences, first three seeds; up to 30 extra XTTS renders)')
    p.add_argument('--advanced-conditioning', action='store_true',
                   help='Search independent speaker embedding cap and reference silence trimming')
    p.add_argument('--speaker-ref-lens', default='')
    p.add_argument('--ref-trim-dbs', default='')
    p.add_argument('--joint-sampling', type=int, default=0,
                   help='Coupled Sobol XTTS sampling candidates (0=off, suggested 12)')
    p.add_argument('--fidelity', action='store_true',
                   help='Shortcut for the fidelity profile: --objective both, advanced conditioning, '
                        'joint sampling (12), beam probing (width 2), a DE audio search with the fidelity '
                        'criterion, a 8 dB EQ limit, weights .3/.7 and budgets sized for all of it. Each '
                        'of those keeps a value given explicitly on the command line. Speed, pan and '
                        'limiter stay held (add --search-all-fields to free them).')
    p.add_argument('--max-ref-lens', default='')
    p.add_argument('--max-ref-len', type=int, default=30)
    p.add_argument('--probe-texts', type=int, default=2)
    p.add_argument('--adopt-alpha', type=float, default=None,
                   help='Optimiser: chance of adopting pure noise per search stage '
                        '(default: the optimiser\'s 0.05; 1 = any gain wins, the old rule)')
    p.add_argument('--text', help='Search sentence in the selected language')
    p.add_argument('--unseen-text', help='Optional independent sentence for the final Comparator check')
    p.add_argument('--probe-text-file', help='Custom search sentences, one per line')
    p.add_argument('--holdout-text-file', help='Custom unseen sentences, one per line')
    p.add_argument('--audio-holdout-file', help='Separate sentences for selecting the audio effects, one per line')
    p.add_argument('--w-accent', type=float, default=0.6)
    p.add_argument('--w-identity', type=float, default=0.4)
    p.add_argument('--keep-seconds', type=float, default=45.0, help='Curated reference length (default: 45)')
    p.add_argument('--no-curate', action='store_true', help='Skip curation (use the raw reference)')
    p.add_argument('--recurate', action='store_true', help='Redo curation even if the curated file exists')
    p.add_argument('--no-auto-text', action='store_true',
                   help='Comparator: do not transcribe the reference (use its default text)')
    p.add_argument('--target-dbfs', type=float, default=None,
                   help='Comparator: fit the volume toward this absolute RMS level '
                        '(e.g. -20) instead of matching a quiet reference')
    p.add_argument('--fit-identity', action='store_true',
                   help='Comparator: also search post-processing settings that raise '
                        'ECAPA identity (not just spectral tone)')
    p.add_argument('--no-save-preset', action='store_true',
                   help='Do not store the final blocks in Voice_Presets/')
    p.add_argument('--preset-name', action='append', default=None, metavar='NAME',
                   help="Preset name for the corresponding --voice, in order. "
                        "Repeat it once per voice; pass '-' to skip that voice. "
                        "Default: derived from each reference file.")
    p.add_argument('--keep-preset-history', action='store_true',
                   help="Never overwrite: a re-run of the same voice keeps the "
                        "previous preset, curated reference and clone, numbering "
                        "the new ones _2, _3 ... Stored as "
                        "'<name> (2)', '(3)'... so two runs can be compared. "
                        "Without it, the previous preset for that name is replaced.")
    p.add_argument('--precise', action='store_true', default=True,
                   help='Analyser: pyin precise mode (default). --fast disables it.')
    p.add_argument('--fast', dest='precise', action='store_false',
                   help='Analyser: quick F0 estimation instead of the precise pass')
    p.add_argument('--f0-engine', default='pyin', choices=['auto', 'crepe', 'pyin'],
                   help='Analyser: F0 estimator (default: pyin)')
    p.add_argument('--analysis', default='praat', choices=['praat', 'librosa'],
                   help='Analyser: Praat metrics (HNR/shimmer/jitter/formants) or '
                        'librosa only')
    p.add_argument('--emit-suggestions', action='store_true',
                   help='Analyser: put the measured NR/comp/de-ess into the [] '
                        'instead of zeros (unvalidated heuristics — test them)')
    p.add_argument('--eq-weighting', default=['a'], type=eq_weightings,
                   help="Comparator: where EQ errors count. 'a' = equal-loudness "
                        "(default; below ~180 Hz every frequency gets a floor weight), "
                        "'voice' = the reference's own spectrum, 'blend' = both. "
                        "Several, e.g. a+blend: the first gives the preset, each "
                        "further one another tone fit of the SAME clone, written next "
                        "to it and stored as '<preset> <weighting>' for a blind A/B.")
    p.add_argument('--screen-audio', action='store_true',
                   help='Comparator: sensitivity screening of each audio parameter '
                        '(which knobs move identity for this voice)')
    p.add_argument('--optimise-audio', default='none', choices=['none','nelder','de'],
                   help='Comparator: trial of every free audio field, joint search '
                        'against the --audio-objective, pruning, validation on other '
                        'sentences (default: none = tone fit only)')
    p.add_argument('--optimise-budget', type=int, default=400,
                   help='Comparator: strict fit evaluation budget per EQ alternative, '
                        'including the all-field trial and the pruning (default: 400)')
    p.add_argument('--audio-objective', choices=['identity', 'fidelity'], default='fidelity',
                   help='What the --optimise-audio search scores. fidelity (default): ECAPA identity '
                        'plus an acoustic profile of the voiced speech, with up to --audio-finalists '
                        'candidates checked on three other sentences (ASR and identity guards). '
                        'identity: ECAPA, or the timbre term of --objective, as in 3.9')
    p.add_argument('--audio-min-gain', type=float, default=.005,
                   help='fidelity search: smallest paired gain, on the three checking sentences, '
                        'that can adopt a candidate (an engineering threshold, default .005)')
    p.add_argument('--audio-finalists', type=int, default=3,
                   help='fidelity search: candidates checked on the other sentences (1..5, default 3)')
    p.add_argument('--eq-limit', type=float, default=4., help='Maximum absolute EQ gain per band')
    p.add_argument('--search-all-fields', action='store_true',
                   help='Comparator: let --optimise-audio change speed, pan and '
                        'limiter too (held by default: ECAPA cannot judge them)')
    p.add_argument('--beam-width', type=int, default=3,
                   help='Beam width for --probe-beams (2 on a 4 GB card)')
    p.add_argument('--probe-beams', action='store_true',
                   help='Optimiser: also probe beam-search/greedy decoding on the winner')
    p.add_argument('--whisper-model', default='small')
    p.add_argument('--device', default=None, help='cpu or cuda (default: auto)')
    p.add_argument('--prosody', action='store_true',
                   default=os.getenv('XTTS_STUDIO_PROSODY') == '1',
                   help='Score intonation, pitch range, pace, pauses and acoustic profile')
    p.add_argument('--match-prosody', action='store_true',
                   help='Also create a matched WAV and F0/pauses/formant report for each tone fit')
    p.add_argument('--second-speaker', action='store_true',
                   default=os.getenv('XTTS_STUDIO_SECOND') == '1',
                   help='Use WeSpeaker ResNet34-LM in addition to ECAPA')
    args = p.parse_args()
    if args.fidelity:
        explicit = {arg.split('=', 1)[0] for arg in sys.argv[1:]}
        if '--objective' not in explicit:
            args.objective = 'both'
        if '--audio-objective' not in explicit:
            args.audio_objective = 'fidelity'
        args.advanced_conditioning = True
        args.probe_beams = True
        if '--beam-width' not in explicit:
            args.beam_width = 2
        if '--eq-limit' not in explicit:
            args.eq_limit = 8.
        if not explicit.intersection(('--w-accent', '--w-identity')):
            args.w_accent, args.w_identity = .3, .7
        if '--joint-sampling' not in explicit:
            args.joint_sampling = 12
        if '--optimise-audio' not in explicit:
            args.optimise_audio = 'de'
        if '--cond-budget' not in explicit:
            args.cond_budget = 80
        if '--budget' not in explicit:
            from search_plan import pipeline_sampling_budget, parse_ints, joint_sampling_plan
            texts = max(1, min(5, args.probe_texts))
            args.budget = (pipeline_sampling_budget(parse_ints(args.seeds), args.probe_beams, texts)
                           + joint_sampling_plan(args.joint_sampling, texts))
    if (not math.isfinite(args.audio_min_gain) or args.audio_min_gain <= 0
            or not 1 <= args.audio_finalists <= 5):
        p.error('audio-min-gain must be finite and positive; audio-finalists must be in 1..5')
    if not 0 <= args.joint_sampling <= 64:
        p.error('joint-sampling must be in 0..64')
    if not math.isfinite(args.eq_limit) or args.eq_limit <= 0:
        p.error('eq-limit must be finite and positive')
    if args.optimise_audio != 'none' and args.optimise_budget < 64:
        p.error('optimise-budget must be at least 64 for an all-field search')
    if args.optimise_audio != 'none':
        from audio_parameter_search import EDITORIAL_FIELDS, worst_case_budget
        held = {} if args.search_all_fields else EDITORIAL_FIELDS
        need = max(64, worst_case_budget(args.eq_limit, args.target_dbfs is not None, held))
        if args.optimise_budget < need:
            p.error(f'optimise-budget must be at least {need} for this search '
                    '(every free field tried, then pruned)')

    py = sys.executable
    S = lambda name: os.path.join(SCRIPT_DIR, name)
    results = []

    specs = []
    for values in args.voice:
        try:
            specs.append(_voice_spec(values))
        except ValueError as exc:
            p.error(str(exc))
    for idx, (files, _lang) in enumerate(specs):
        for path in files:
            if not os.path.exists(path):
                sys.exit(f"[ERR] Not found: {path} (voice {args.start_num + idx})")

    for idx, (files, lang) in enumerate(specs):
        n = args.start_num + idx
        ref = files[0]           # names the clone, the preset and the recap
        several = len(files) > 1
        shown = os.path.basename(ref) + (f"  (+{len(files) - 1} clip(s))" if several else '')
        print(f"\n{'#'*70}\n#  VOICE {n}  [{lang}]  {shown}\n{'#'*70}")
        if several:
            print("[*] " + f"{len(files)} clips of one speaker: "
                  + ', '.join(os.path.basename(x) for x in files))
        for note in reference_notes(files):
            print(f"[!] {note}")

        # ── 1. Curation ───────────────────────────────────────────────────────
        curation = dict(file=ref, status='skipped (--no-curate)')
        clips = list(files)      # what XTTS clones from; the optimiser picks among them
        if several:
            if args.no_curate:
                print("[*] Curation skipped (--no-curate): the clips are used as they are")
            else:
                outputs = [os.path.splitext(x)[0] + '_curated.wav' for x in files]
                if args.keep_preset_history and args.recurate:
                    outputs = [_free_name(o) for o in outputs]
                curation = dict(files=list(files), status=f'new, keep target {args.keep_seconds:g} s in all')
                if all(os.path.exists(o) for o in outputs) and not args.recurate:
                    clips = outputs
                    print("[*] Curated clips already exist -> reusing them (--recurate to redo)")
                    curation['status'] = 'existing files reused (--recurate to redo)'
                else:
                    cmd = [py, S('curate_reference.py'), *files, '--outputs', *outputs,
                           '--keep-seconds', str(args.keep_seconds), '--no-reference-notes']
                    if args.device:
                        cmd += ['--device', args.device]
                    rc, _out = run_stream(cmd, f'V{n} 1/4 CURATE')
                    m = re.search(r'^CURATED_JSON: (\[.*\])\s*$', _out or '', re.M)
                    try:
                        clips = json.loads(m.group(1)) if m else []
                    except ValueError:
                        clips = []
                    if rc != 0 or not clips or not all(os.path.isfile(c) for c in clips):
                        sys.exit(f"[ERR] Curation failed for voice {n}")
                    if len(clips) < len(files):
                        print(f"[!] {len(files) - len(clips)} clip(s) dropped by the curation "
                              f"(too little coherent speech left)")
                curation['clips'] = list(clips)
            # The analyser and the tone fit read one file: the clips end to end.
            work = os.path.splitext(ref)[0] + '_clips.wav'
            if args.keep_preset_history:
                work = _free_name(work)
            join_clips(clips, work)
            curation['file'] = work
            print(f"[*] {len(clips)} clip(s) joined for the analysis and the tone fit -> "
                  f"{os.path.basename(work)}; XTTS gets them as separate references")
        elif args.no_curate:
            work = ref
            print("[*] Curation skipped (--no-curate)")
        else:
            base, _ = os.path.splitext(ref)
            work = base + '_curated.wav'
            if args.keep_preset_history and args.recurate:
                # Only when re-curating: without --recurate an existing curated
                # file is REUSED on purpose, and numbering it would silently
                # curate again every run.
                work = _free_name(work)
            curation = dict(file=work, status=f'new, keep target {args.keep_seconds:g} s')
            if os.path.exists(work) and not args.recurate:
                print(f"[*] Curated file already exists -> reusing {os.path.basename(work)} "
                      f"(--recurate to redo)")
                curation['status'] = 'existing file reused (--recurate to redo)'
            else:
                cmd = [py, S('curate_reference.py'), ref, '-o', work,
                       '--keep-seconds', str(args.keep_seconds), '--no-reference-notes']
                if args.device:
                    cmd += ['--device', args.device]
                rc, _out = run_stream(cmd, f'V{n} 1/4 CURATE')
                if rc != 0 or not os.path.exists(work):
                    sys.exit(f"[ERR] Curation failed for voice {n}")
        if not args.no_curate:
            # What the curation kept: a long source can still leave little.
            kept = reference_notes(clips if several else [work])
            for note in kept:
                if note.startswith('Only'):
                    print(f"[!] After curation: {note}")

        # ── 2. Analysis (priors) ──────────────────────────────────────────────
        cmd = [py, S('voice_analyser.py'), '--f0-engine', args.f0_engine,
               '--start-num', str(n)]
        if args.precise:
            cmd += ['--precise']
        if args.analysis == 'librosa':
            cmd += ['--no-praat']
        if args.emit_suggestions:
            cmd += ['--emit-suggestions']
        cmd += [work, lang]
        rc, out = run_stream(cmd, f'V{n} 2/4 ANALYSE')
        # Same one-line voice description the analyser writes into a preset, so
        # a pipeline-saved preset identifies the speaker just as well.
        def _grab(pat, cast=str, default=None):
            m = re.search(pat, out)
            try:
                return cast(m.group(1)) if m else default
            except Exception:
                return default
        _vt = _grab(r'Voice type\s*:\s*(.+)')
        _f0 = _grab(r'F0 median\s*:\s*([\d.]+)', float)
        _vr = _grab(r'Voiced ratio\s*:\s*(\d+)%', int)
        _rm = _grab(r'RMS level\s*:\s*(-?[\d.]+)', float)
        _sn = _grab(r'Estimated SNR\s*:\s*([\d.]+)', float)
        _acoustics = None
        if _vt:
            _bits = [_vt.strip()]
            if _f0 is not None: _bits.append(f"F0 {_f0:.0f} Hz")
            if _vr is not None: _bits.append(f"{_vr}% voiced")
            if _rm is not None: _bits.append(f"{_rm:.1f} dBFS")
            if _sn is not None: _bits.append(f"SNR {_sn:.0f} dB")
            _acoustics = ' | '.join(_bits)
        xb = RE_XTTS.findall(out)
        ab = RE_AUDIO.findall(out)
        if rc != 0 or not xb or not ab:
            sys.exit(f"[ERR] Analysis failed for voice {n} (no blocks found)")
        xtts_prior, audio_block = xb[-1], ab[-1]
        print(f"\n[pipeline] priors: {xtts_prior}")
        print(f"[pipeline] audio : {audio_block}")

        # ── 3. Optimisation (seed + temp by measured objective) ───────────────
        refs_for_xtts = clips if several else [work]
        cmd = [py, S('xtts_optimize.py'), *refs_for_xtts, lang,
               '--xtts-block', xtts_prior, '--seeds', args.seeds,
               '--budget', str(args.budget), '--method', 'rsm',
               '--w-accent', str(args.w_accent), '--w-identity', str(args.w_identity),
               '--whisper-model', args.whisper_model,
               '--cond-budget', str(args.cond_budget),
               '--gpt-chunks', args.gpt_chunks,
               '--max-ref-len', str(args.max_ref_len),
               '--probe-texts', str(args.probe_texts)]
        if args.max_ref_lens.strip():
            cmd += ['--max-ref-lens', args.max_ref_lens]
        lab_flags = (['--prosody'] if args.prosody else []) + (
            ['--second-speaker'] if args.second_speaker else [])
        cmd.extend(lab_flags)
        if args.compare_passages:
            cmd += ['--compare-passages']
        if args.advanced_conditioning:
            cmd += ['--advanced-conditioning']
        if args.joint_sampling:
            cmd += ['--joint-sampling', str(args.joint_sampling)]
        if args.speaker_ref_lens.strip():
            cmd += ['--speaker-ref-lens', args.speaker_ref_lens]
        if args.ref_trim_dbs.strip():
            cmd += ['--ref-trim-dbs', args.ref_trim_dbs]
        if args.objective != 'identity':
            cmd += ['--objective', args.objective]
        if args.gpt_cond_lens and args.gpt_cond_lens.strip():
            cmd += ['--gpt-cond-lens', args.gpt_cond_lens.strip()]
        for option, value in (('--text', args.text), ('--probe-text-file', args.probe_text_file),
                              ('--holdout-text-file', args.holdout_text_file)):
            if value:
                cmd += [option, value]
        if args.probe_beams:
            cmd += ['--probe-beams', '--beam-width', str(args.beam_width)]
        if args.adopt_alpha is not None:
            cmd += ['--adopt-alpha', str(args.adopt_alpha)]
        if args.device:
            cmd += ['--device', args.device]
        # Named before the search, so that the unseen renders the optimiser
        # keeps sit next to the clone they belong to.
        base, _ = os.path.splitext(ref)
        clone_out = base + '_pipeline_clone.wav'
        if args.keep_preset_history:
            # The clone is what gets listened to, and comparing two runs by ear
            # is the only way to judge them -- overwriting it destroys the very
            # thing the comparison needs.
            clone_out = _free_name(clone_out)
        cmd += ['--holdout-wav-prefix', os.path.splitext(clone_out)[0] + '_holdout']
        with tempfile.TemporaryDirectory(prefix='xtts_result_') as result_dir:
            result_path = os.path.join(result_dir, 'winner.json')
            cmd += ['--result-json', result_path]
            rc, out = run_stream(cmd, f'V{n} 3/4 OPTIMISE')
            if rc != 0:
                sys.exit(f"[ERR] Optimisation failed for voice {n}")
            try:
                with open(result_path, encoding='utf-8') as f:
                    result = json.load(f)
                if result.get('schema_version') != 1:
                    raise ValueError('Unsupported optimiser result format')
                xtts_win = result['xtts_block']
                validate(parse_block(xtts_win))
                clone_refs = result['selected_refs']
                if not clone_refs or not all(isinstance(r, str) and os.path.isfile(r)
                                             for r in clone_refs):
                    raise ValueError('Missing winning cloning references')
                _sc = result['scores']
                _opt = result
                # Stages the budget cut short: the recap repeats them, since
                # the optimiser's own warning scrolls away in a long run.
                _cut = dict(result.get('truncated_stages') or {})
                # Same for the unseen sentences: which ones failed, and where
                # their renders are.
                _unseen = list(result.get('holdout_detail') or [])
                _alerts = list(result.get('holdout_alerts') or [])
                # And what the confirmation (C6) found, when it ran.
                _confirm = result.get('conditioning_confirmation')
                if not isinstance(_confirm, dict):
                    _confirm = None
            except (OSError, ValueError, KeyError, TypeError) as exc:
                sys.exit(f"[ERR] Cannot read optimiser winner: {exc}")
        print(f"\n[pipeline] winner: {xtts_win}")

        # ── 4. Closed-loop tone fit ───────────────────────────────────────────
        cmd = [py, S('voice_comparator.py'), work, lang,
               '--clone-refs', *clone_refs,
               '--xtts-block', xtts_win, '--audio-block', audio_block,
               '--output-optimised', clone_out,
               '--output', os.path.splitext(clone_out)[0]+'_base.wav',
               '--output-raw', os.path.splitext(clone_out)[0]+'_raw.wav',
               '--whisper-model', args.whisper_model]
        if args.text:
            cmd += ['--text', args.text]
        if args.holdout_text_file and not (args.audio_holdout_file or
                (args.optimise_audio != 'none' and args.audio_objective == 'fidelity')):
            with open(args.holdout_text_file, encoding='utf-8-sig') as handle:
                candidates = [line.strip() for line in handle if line.strip() and not line.lstrip().startswith('#')]
            chosen = next((t for t in candidates if t.casefold() != (args.text or '').strip().casefold()), None)
            if chosen:
                cmd += ['--holdout-text', chosen]
        if not args.no_auto_text:
            cmd += ['--auto-text']
        # What every tone fit of this voice shares, the further ones included.
        holdout = (cmd[cmd.index('--holdout-text'):cmd.index('--holdout-text') + 2]
                   if '--holdout-text' in cmd else [])
        shared = ['--eq-limit', str(args.eq_limit)] + lab_flags
        if args.unseen_text:
            shared += ['--unseen-text', args.unseen_text]
        if args.target_dbfs is not None:
            shared += ['--target-dbfs', str(args.target_dbfs)]
        if args.fit_identity:
            shared += ['--fit-identity']
        if args.optimise_audio != 'none':
            shared += ['--optimise-audio', args.optimise_audio,
                       '--optimise-budget', str(args.optimise_budget),
                       '--audio-objective', args.audio_objective,
                       '--audio-min-gain', str(args.audio_min_gain),
                       '--audio-finalists', str(args.audio_finalists)]
            if args.audio_objective == 'identity' and args.objective != 'identity':
                # The [] search judges the final clone with the same second term
                # as the {} search: ECAPA cannot see most effects.
                shared += ['--objective', args.objective]
            selection_file = args.audio_holdout_file or args.holdout_text_file
            if selection_file:
                shared += ['--audio-holdout-file', selection_file]
            if args.audio_objective == 'fidelity':
                history = list(dict.fromkeys(_opt.get('search_texts', [])
                    + _opt.get('conditioning_texts', []) + _opt.get('holdout_texts', [])))
                shared += ['--exclude-unseen-texts-json', json.dumps(history, ensure_ascii=False)]
            if args.search_all_fields:
                shared += ['--search-all-fields']
        if args.device:
            shared += ['--device', args.device]
        cmd += shared
        if args.eq_weighting[0] != 'a':
            cmd += ['--eq-weighting', args.eq_weighting[0]]
        if args.screen_audio:
            cmd += ['--screen-audio']
        rc, out = run_stream(cmd, f'V{n} 4/4 TONE FIT')
        m = RE_NEXT.search(out)
        if rc != 0 or not m:
            sys.exit(f"[ERR] Comparator failed for voice {n}")
        # A failed audio search leaves the tone fit, a complete result: the run
        # goes on, and the recap repeats the failure, which scrolls away.
        search_failed = []
        if args.optimise_audio != 'none' and AUDIO_SEARCH_FAILED in out:
            search_failed.append(dict(weighting=args.eq_weighting[0],
                                      report=_audio_report(out)))
        audio_fit = m.group(1)
        _report = _audio_report(out)
        _timbre = _timbre_json(out)
        _fit = None
        try:
            _fit_match = RE_FIT.search(out)
            _fit = json.loads(_fit_match.group(1)) if _fit_match else None
        except ValueError:
            pass

        # Further EQ weightings: the SAME clone fitted again, against the same
        # stretch of the reference, so that only the weighting differs. No rule
        # says which one suits a voice; a blind A/B does.
        alternatives = []
        fit_input = RE_FIT.search(out)
        for weighting in args.eq_weighting[1:]:
            if not fit_input:
                print(f"[!] The comparator did not report what it fitted on: "
                      f"no '{weighting}' fit for voice {n}")
                break
            fit = json.loads(fit_input.group(1))
            alt_out = os.path.splitext(clone_out)[0] + f'_{weighting}.wav'
            if args.keep_preset_history:
                alt_out = _free_name(alt_out)
            with tempfile.TemporaryDirectory(prefix='xtts_fit_') as alt_dir:
                alt = [py, S('voice_comparator.py'), work, lang,
                       '--clone-refs', *clone_refs,
                       '--xtts-block', xtts_win, '--audio-block', audio_block,
                       '--raw-clone', os.path.splitext(clone_out)[0] + '_raw.wav',
                       '--text', fit['text'], '--eq-weighting', weighting,
                       '--no-identity-check', '--output-optimised', alt_out,
                       '--output', os.path.join(alt_dir, 'base.wav'),
                       '--output-raw', os.path.join(alt_dir, 'raw.wav'),
                       '--whisper-model', args.whisper_model, *shared, *holdout]
                if fit.get('interval'):
                    alt += ['--reference-interval', *[repr(float(x)) for x in fit['interval']]]
                rc_alt, out_alt = run_stream(alt, f'V{n} 4/4 TONE FIT ({weighting})')
            m_alt = RE_NEXT.search(out_alt)
            if rc_alt != 0 or not m_alt:
                print(f"[!] The '{weighting}' tone fit failed for voice {n}: "
                      f"only '{args.eq_weighting[0]}' is kept")
                continue
            if args.optimise_audio != 'none' and AUDIO_SEARCH_FAILED in out_alt:
                search_failed.append(dict(weighting=weighting, report=_audio_report(out_alt)))
            alternatives.append(dict(weighting=weighting, clone=alt_out,
                                     audio=set_lang(renumber(m_alt.group(1), n), lang),
                                     report=_audio_report(out_alt),
                                     timbre=_timbre_json(out_alt)))

        # Identity on UNSEEN text, if the comparator measured it: that is the
        # figure matching real usage, so it belongs in the preset.
        _mu = re.search(r'([\d.]+) on UNSEEN text', out)
        if _mu:
            _sc['identity_unseen'] = float(_mu.group(1))
        results.append(dict(n=n, lang=lang, ref=ref, clips=list(files) if several else None,
                            target=work, clone=clone_out,
                            xtts=renumber(xtts_win, n),
                            audio=set_lang(renumber(audio_fit, n), lang),
                            scores=_sc, acoustics=_acoustics, references=clone_refs,
                            cut=_cut, weighting=args.eq_weighting[0],
                            alternatives=alternatives, unseen=_unseen, alerts=_alerts,
                            confirmation=_confirm, search_failed=search_failed,
                            opt=_opt, xtts_prior=xtts_prior, audio_prior=audio_block,
                            curation=curation, fit=_fit, report=_report, timbre=_timbre))
        if args.match_prosody:
            _match_output(results[-1])

    # ── Final recap ───────────────────────────────────────────────────────────
    print(f"\n\n{'='*70}\n  [*] PIPELINE COMPLETE — READY TO PASTE\n{'='*70}")
    for r in results:
        extra = f"  (+{len(r['clips']) - 1} clip(s))" if r.get('clips') else ''
        print(f"\n  # Voice {r['n']} [{r['lang']}]  {os.path.basename(r['ref'])}{extra}")
        print(f"  {r['xtts']}")
        print(f"  {r['audio']}")
        print('# Clone references: ' + json.dumps(r['references']))
        if r['opt'].get('expression'):
            from voice_expression import line
            ex = r['opt']['expression']
            for row in ex['measurements']:
                print(f"  # {ex['source']}: {line(row)}")
        if r['opt'].get('passage_comparison'):
            from reference_passages import summary
            print('  # ' + summary(r['opt']['passage_comparison']))
        if args.optimise_audio == 'none':
            print('  # Audio search off: tone fit only; no separate effect trials.')
        else:
            import audio_parameter_search as APS
            rep = _read_json(r['report']) if r.get('report') else None
            if not rep:
                print('  # Audio search: no readable report; trials unknown.')
            elif rep.get('error'):
                print('  # Audio search failed; kept the tone fit: ' + _ml(rep['error']))
            else:
                verdict = 'adopted' if rep.get('adopted') else 'not adopted; kept the tone fit'
                print(f"  # Audio search: {verdict}. Report: {r['report']}")
                for line in APS.zero_review(rep):
                    print('  # ' + line)
        if r.get('cut'):
            print(f"  # [!] Optimiser stages cut short by the budget: "
                  f"{', '.join(r['cut'])} -- raise --budget / --cond-budget")
        c = r.get('confirmation')
        if c and c.get('finalists'):
            best = max(f['mean'] for f in c['finalists']) - c['base_mean']
            verdict = (f"adopted {c.get('winner')}" if c.get('adopted')
                       else f"kept the base {c.get('base')}")
            print(f"  # Conditioning confirmation on seeds {' '.join(str(x) for x in c['seeds'])}: "
                  f"{verdict} (best candidate {best:+.3f} over the base, bar {c['bar']:.3f})")
            if not c.get('adopted') and c.get('screening_winner') not in (None, c.get('base')):
                print(f"  # The screening's {c['screening_winner']} won on one draw only: "
                      f"not confirmed")
        print(f"  # Listen before generating: {r['clone']}")
        if r.get('prosody_file'):
            print(f"  # Matched listening copy (outside the audio block): {r['prosody_file']}")
        if r.get('timbre') and _timbre_recap(r['timbre']):
            print(f"  # {_timbre_recap(r['timbre'])}")
        kept = [u.get('wav') for u in r.get('unseen') or [] if u.get('wav')]
        if kept:
            print("  # Unseen sentences of the hold-out (raw XTTS, as scored): "
                  + '  '.join(kept))
        for alert in r.get('alerts') or []:
            print(f"  # [!] Unseen sentence {alert.get('sentence')}: {alert.get('reason')}"
                  f" -- listen to it before generating")
        for failure in r.get('search_failed') or []:
            print(f"  # [!] Audio search failed ('{failure['weighting']}' fit): its [] is "
                  f"the tone fit -- see {failure['report'] or 'the comparator log'}")
        for a in r.get('alternatives') or []:
            if a.get('prosody_file'):
                print(f"  # Matched {a['weighting']} copy: {a['prosody_file']}")
            # Commented out: pasting the recap must give one [] per voice.
            print(f"  # Same clone, tone fit with EQ weighting '{a['weighting']}' instead "
                  f"of '{r['weighting']}': {a['clone']}")
            print(f"  # {a['audio']}")
            print(f"  # Blind A/B: python listening_test.py {shlex.quote(r['clone'])} "
                  f"{shlex.quote(a['clone'])} --reference "
                  f"{shlex.quote(r['target'] if r.get('clips') else r['ref'])}")
    # ── Save each voice into the preset library ──────────────────────────────
    # This is the natural moment: the blocks are complete and the scores are
    # known. Without it the result lives only in a console you will close.
    if not args.no_save_preset:
        try:
            import voice_presets as VP
            print(f"\n  Saved to {os.path.basename(VP.PRESET_DIR)}/:")
            names = args.preset_name or []
            for i, r in enumerate(results):
                # One name per voice, in --voice order. '-' skips that voice,
                # so a multi-voice run stores exactly the ones you named.
                nm = names[i].strip() if i < len(names) else ''
                if nm == '-':
                    continue
                if not nm:
                    nm = VP.name_from_reference(r['ref'])
                try:
                    info = _preset_info(args, r)
                except Exception as exc:
                    # Commentary only: the blocks are saved without it.
                    info = None
                    print(f"  [!] Preset information skipped: {exc}")
                saved = VP.save(nm, r['xtts'], r['audio'],
                                reference=r['target'] if r.get('clips') else r['ref'],
                                source='pipeline', scores=r.get('scores'),
                                acoustics=r.get('acoustics'), references=r['references'],
                                overwrite=not args.keep_preset_history, info=info)
                print(f"    '{saved}'  {VP.describe(saved)}")
                for a in r.get('alternatives') or []:
                    # The identity on unseen text was measured with the first fit.
                    scores = {k: v for k, v in (r.get('scores') or {}).items()
                              if k != 'identity_unseen'}
                    alt_saved = VP.save(
                        f"{nm} {a['weighting']}", r['xtts'], a['audio'],
                        reference=r['target'] if r.get('clips') else r['ref'],
                        source='pipeline', scores=scores, acoustics=r.get('acoustics'),
                        references=r['references'], overwrite=not args.keep_preset_history,
                        info=_alt_info(args, r, a, saved) if info else None,
                        note=(f"same clone as '{saved}', tone fit with EQ weighting "
                              f"'{a['weighting']}' instead of '{r['weighting']}'"))
                    print(f"    '{alt_saved}'  {VP.describe(alt_saved)}")
            print(f"    (insert them in the [Gen] editor via the Voice preset bar)")
        except Exception as e:
            print(f"  [!] Preset save failed: {e}")

    print(f"\n  Scores are proxies (accent/identity) -- they don't hear naturalness.")
    print(f"  LISTEN to each *_pipeline_clone.wav; if diction/naturalness is off,")
    print(f"  sweep temp +/-1 step around the winner in the Validator and trust your ear.")
    print("[OK] Done.")


if __name__ == '__main__':
    main()
