# Changelog

What changed in the scripts of `Python_Scripting/`, why, and what was
measured. The [README](README.md) describes how the tools work now.

> **What these corrections do not do.** None of them raises the identity
> ceiling of zero-shot XTTS. They make what is measured, what is tuned and
> what is rendered the same thing, and make the tools say when a result is
> within the noise. Judge every voice by ear, blind, on sentences it was not
> tuned on.

---

## 3.12.0 — 2026-12-29 — Voice Lab: fine-tuning, prosody matching, extra scores

- **[Train] Voice**: prepare and review a corpus, fine-tune the XTTS GPT with the
  coqui-tts 0.28 trainer, reload the export strictly, compare it with the original.
  The run works on a copy of the base model. Low VRAM trains 13.7 of 518 million
  parameters, for 4 GB cards. A model list under the player applies to every tool;
  presets and `.med` projects save the choice.
- **Match prosody** (`prosody_match.py`): pitch median, range and endings matched
  to a reference by Praat overlap-add, in [Pit], beside each pipeline fit
  (`--match-prosody`) and per sentence in [Gen]. Four real phrases shifted by +3
  and -2 semitones came back within 2 Hz of the original.
- In [Gen], matching each sentence to the reference median made the reading
  monotone: on 68 sentences the spread of sentence medians fell from 1.47 to 0.20
  semitone, and 67 takes changed although the voice was its own reference. The
  offset is now measured on the voice (median of the sentences so far) and each
  sentence keeps its own distance to it, up to 1 semitone: spread 0.78, 34 takes
  untouched. A voice 3.4 semitones too high comes from 239 to 200 Hz (target 195)
  with its spread kept. Pauses are left to the script. `--prosody-strength 1..100`.
- Optional prosody, acoustic and WeSpeaker ResNet34-LM scores in the optimiser, the
  fidelity audio search and Takes per phrase; comparison of separate passages of
  one reference; the report lists the trials behind each effect left at zero.
- `Voice_Lab/` (recordings, corpora, weights) added to `.gitignore`.
- Not measured: the gain of a trained model on a real voice, and WeSpeaker with its
  weights. Off by default: with nothing ticked and the original model, a render is
  the 3.11.5 one.

## 3.11.5 — 2026-12-09 — Broken takes rendered again

- XTTS sometimes babbles inside a sentence: 1 to 3 s of guttural, pitchless
  breath, mostly where one call holds two sentences, a `:` or `;`, or a long
  comma list. The generator now checks every take after the `[]` chain
  (`take_guard.py`) and renders it again with seed + 1000, + 2000… when it holds
  0.7 s or more of loud frames with no period between 70 and 450 Hz, or when its
  speech lasts longer than words / (2.3 × speed) + 1.5 s. After 3 extra seeds it
  keeps the least broken take and names the sentence to shorten. `--take-guard
  0..5` sets the number of extra seeds; 0 turns the check off. Takes per phrase
  checks each of its takes the same way.
- Measured on two renders of *La mémoire du riff* (voice isolated by
  subtracting the known bed): six faulty sentences held 0.8 to 1.8 s of
  pitchless noise, two more ran 1.4 and 2.4 s past the length limit; every other
  sentence held at most 0.55 s. Heuristic margins: write one sentence per
  line, without `:` or `;`, and listen.

## 3.11.4 — 2026-12-05 — Brainwave Studio: global session envelope and live profiles

- Add one optional global music envelope across the assembled session, with
  fixed-second edges or session-relative shapes. Keep local per-segment
  settings when switching scopes. Save both sets in the session file.
- Use the same timeline for session playback, streaming export and selected
  excerpts, including short segments and looping music. When a requested
  crossfade exceeds a neighbor's available audio, overlap only the available
  frames so both renderers keep the remainder of the audio.
- Offer 16 trapezoid timings plus custom whole percentages on all three levels.
  Show the profile name and values immediately on selection; handle native
  Tk popdown focus without looking it up as a Python widget. The level
  caption keeps its full text, and the global music caption sits under its
  row so the panel stays inside the fixed-size window.
- Include two 26-second listening presets with the same global bed and levels
  so the difference between per-segment and whole-session envelopes is audible.

## 3.11.3 — 2026-12-04 — Brainwave Studio: trapezoid level envelopes

- Add `trapezoid` (straight in dB) and `trapezoid smooth` (raised cosine) for
  the beat, segment music and global music. The first level is the plateau;
  the second is both endpoints. No third level is required.
- Each envelope can select 20/60/20 (default), 10/80/10 or 20/70/10. The GUI
  shows the phase lengths in seconds; saving the timing as a ratio lets the
  envelope follow length edits and segments of different durations.
- Single Export copies the selected segment's applied global envelope. Single
  Play honours a session fade below 2 s, so a zero-fade comparison stays dry.
- Include a four-segment, 40 s listening comparison with a sustained chord.

## 3.11.2 — 2026-12-04 — Brainwave Studio: levels that move during a segment

Asked for: two values for Beat level, the second switched on by a box, and the
level going from one to the other over the segment, as a ramp or with another
shape; the same for the music; stored in the segments.

### Added

- **Second level** under Beat level and under Music level, and next to the
  global music level of the session panel: a second value (dB) and a shape,
  `ramp`, `triangle`, `gaussian`, `high-pass` or `low-pass`. Ramp goes from
  the first value to the second; triangle and gaussian rise from the second
  to the first at mid-segment and back; high-pass rises from the second to the
  first and holds it, low-pass holds the first and falls to the second, drawn
  like a first-order Bode plot (flat, knee at mid-segment, straight slope in
  dB). Curves are computed in dB.
- Segments and `.seg` files carry `tone_level2`/`tone_shape`,
  `music_level2`/`music_shape` and `global_level2`/`global_shape`, written only
  when set; `validate_segment` checks them. Segment lines show
  `beat -12/-30dB tri`.
- The three renders apply them: the single-segment preview (`render`), Play
  session (`build_session`) and the streamed export (`stream_session`, block
  by block at each block's position in the segment). The global music level
  follows each segment's curve and glides across crossfades from one curve to
  the next. Drone and noise ticked under `also:` follow the moving beat level.
- Headroom of the streamed export counts each level at its peak.
- Apply and Apply to all write the global second level; Update keeps it;
  Remove global removes it with the level. Play with Loop squeezes a shape into
  its 12 s preview and says so.

### Checked

- Without a second level, `render`, `build_session`, `stream_session` (the
  WAV) and the global music gain are bit-identical to 3.11.1 on a three-segment
  session with drone, noise, ducking, rotation, segment music and global music.

### Tests

- `test_3112_level_shapes.py` (18 tests): the five shapes, the Bode mirror,
  inverted shapes, zero levels, validation, `.seg` round trip, the curve
  across stream blocks, stream and in-memory renders agreeing, the preview,
  the global gain and its glide, headroom of a rising level, and in the GUI
  the panel rows, Play, the global row with Apply / Apply to all / Update /
  Remove global, and Save / Load.

## 3.11.1 — 2026-12-01 — ChatGPT's cloning fix, reviewed and completed

ChatGPT wrote a fix on 3.11.0 (`XTTS-Voice-Studio_correctif_clonage.zip`) after
a voice, "Mo", stayed hard to recognise on new sentences: ECAPA 0.43 and 0.37
on its two control sentences. Its report gives the cause without naming it: Mo
was cloned from `vendredi_speakers/speaker_1_curated.wav`, 8.87 s, curated from
`speaker_1.wav`, the 10 s **listening sample** that Who speaks? writes, not from
the 13 minutes of that voice that Separate extracts. The fix is kept, all 691
tests (675 of 3.11.0, 16 of ChatGPT) pass with it, and 3.11.1 adds what makes
that mistake visible.

### From ChatGPT's fix

- Generator: explicit roles, `--voice N FILES` (repeat per voice),
  `--ambient FILE`, `--sound FILE`, used by [Gen]. The older positional form
  guessed a file's role from its folder, so a reference on the desktop could be
  taken for something else; it still works. An empty voice row keeps its
  number, removing a row renumbers the others, and `.med` projects keep empty
  rows.
- **Takes per phrase** (`--voice-takes 1..5`, `voice_takes.py`): 2 to 5 sampled
  takes of each sentence, the preset seed then seed + 1, + 2..., scored after
  the `[]` chain; a take replaces the first when its ECAPA cosine to the mean of
  the voice's references is at least 0.02 higher, Whisper small hears the
  expected language with a word error rate no worse and an ASR score at most
  0.03 lower. If the scorers cannot load, single takes. Default 1.
- Inserting a preset whose reference files moved asks for each file in order,
  or cancels; inserting over other references asks first.
- `text_alignment.spoken_text`: the optimiser, the comparator and the generator
  send XTTS the same text, pitch marks removed and final `.!?` dropped as the
  generator always did. `script_prose` reads sentence files and test texts:
  blocks on a line are dropped and `#` starts a comment, as in a script.
- Fidelity: the three sentences that choose the `[]` effects come from
  `--audio-holdout-file` ([Auto] **Audio selection sentences**) or a new
  built-in set (`probe_texts.audio_selection_texts`, 7 languages), never from
  the sentences that searched or validated the `{}` block. ChatGPT found all
  three of Mo's already used there.
- Pitch marks are removed before the script's comments are read: `{F#4}` lost
  its `#4}`. Each render uses its own temporary file instead of
  `/tmp/temp_tts_v23.wav`.

### Added in 3.11.1

- `reference_checks.py`: a warning, never an error, when a voice's references
  are a Who speaks? listening sample (or a file curated from one) or hold less
  than 15 s. Printed by `curate_reference.py` (`--no-reference-notes` when the
  pipeline runs it), by the pipeline before curation and after it ("After
  curation: Only ... s"), and by the generator for each voice.
- Who speaks? samples are now `speaker_N_listen.wav`, and the console and
  [Vox] say they are for listening only. [Vox] plays the sample named in
  `speakers.json`, so 3.11.0 profiles (`speaker_N.wav`) still play.
- Generator: `ScriptError`. A script that switches to a voice without
  references stops **before the model loads**, with the voice to fill;
  ChatGPT's version stopped when the render reached it, possibly minutes in.
  The command line prints `[ERR] ...`, without a traceback.

### Note

- The optimiser and the comparator no longer send the final punctuation: a
  search run before 3.11.1 and one after do not render the same audio for the
  same seed. Presets stay valid.
- Not committed: ChatGPT's `LIRE-MOI_CLONAGE.md` (French). Its content is here
  and in the README.

### Tests

- `test_voice_take_regressions.py` (ChatGPT, 16 tests) and its one-line update
  of `test_holdout_report_regressions.py`.
- `test_3111_cloning_fix.py` (10 tests): listening samples, notes, curation and
  pipeline warnings, voices of a script, the stop before the model loads, the
  command-line message, sample names in [Vox], old profiles included.
- Updated: `test_3106_multi_clip_voice.py` (the curation command ends with
  `--no-reference-notes`), `test_3110_speaker_select.py` (sample names).
- Full suite: 701 tests, OK in both environments (TTS 0.22.0 and coqui-tts 0.28).

## 3.11.0 — 2026-11-21 — Who speaks? and keep one voice, whole phrases

Seen on optiplex: [Vox] with `--method f0` gave poor results on a recording
with a woman and other voices. By construction: `f0` labels 0.2 s stretches by
pitch, so a word can go female, unknown, then male, and a low female phrase
lands on the wrong side; `ecapa` without references judged 1.5 s windows
clustered at a fixed cosine. Neither chooses a person, and neither keeps
phrases whole, which is what a cloning reference needs.

### Added

- `speaker_select.py`, and in `extract_voices.py`:
  - `--speakers` (**[?] Who speaks?**): finds the voices on ECAPA embeddings of
    2 s windows, writes `speaker_N.wav` (about 10 s of each voice's most
    typical phrases) and `speakers.json` (speech time, whole phrases, median F0,
    centroid) in `<source name>_speakers/`, next to the output or the source.
    The windows are cut in two by 2-means while within-side minus across-side
    cosine, counted between different phrases only, reaches 0.12: the number of
    voices needs no setting, and one speaker stays one voice.
  - `--speaker N` (several: `1,3`) with `--profile`: keeps the phrases of that
    voice whole. A phrase is kept when it is nearest to the voice, no 1 s window
    of it prefers another voice, its cosine clears a threshold calibrated on the
    recording (midway between the 10th percentile of the voice and the 90th of
    the others; at the 90th of the others when they overlap; 0.25 floor), and it
    beats the second voice by `--match-margin`. Doubt goes to `_review.wav`,
    other voices are dropped, `_separation.json` gives each phrase its score and
    reason, and the console the threshold and its rule.
  - A profile made on another recording is accepted with a warning: the voice
    found in one interview can be taken from the next one.
- [Vox]: **[?] Who speaks?** button, **Voice to keep** list (speech time, F0,
  minor voices marked) with **> Play** for each sample. A voice chosen there
  takes precedence over Keep / F0; solo references and SepFormer/pyannote are
  refused with it. Changing the source empties the list.

### Measured

Hugging Face is unreachable from the build machine, so speechbrain's ECAPA
could not run there. The checks used another ECAPA-TDNN trained on VoxCeleb2
(github.com/TaoRuijie/ECAPA-TDNN), on real speech: pyannote-audio's sample
conversation (30 s, two people, fast turns and cross-talk, with its reference
annotation) and speechbrain's test sentences of two speakers set in turns,
three of them without a pause, plus 3 s of a third voice.

| Recording | Voices found | Kept for each voice: right speaker / share of its speech |
|---|---|---|
| Sentences, 2 speakers + 3 s of a third | 3, each pure | 100 % / 75 %, 100 % / 74 %, 100 % / 97 % |
| Conversation with cross-talk | 2 (cut at 0.20) | 88 % / 28 %, 100 % / 34 % |
| One speaker, 6 sentences | 1 (cut refused at 0.02) | 100 % / 64 % |
| One speaker, 6.7 s of the conversation | 1 | 100 % / 77 % |

What did not work, before this version: clustering whole phrases put both
people of the conversation into one voice (each phrase held both); a
silhouette choice of the number of voices split one speaker into seven, one
per phrase, because two windows of one phrase look alike whoever speaks.
Phrases under 1 s, too short to identify, are most of what the kept share
misses. On cross-talk the tool keeps little, and what it keeps can still hold
the other voice under the dominant one: it routes phrases, it does not unmix.
The 0.12 cut and the 0.25 floor are set on that model; confirm them on
speechbrain's with a first real recording.

### Tests

- `test_3110_speaker_select.py` (16 tests): a simulated encoder where a voice
  is a pure tone and a window holding two tones embeds as their mix; phrase
  cutting, one / two / three voices, samples made of whole phrases, mixed and
  short phrases to review, calibration cases, profile round trip and changes,
  voice numbers, CLI rules and default profile path (video included), both
  steps end to end, and the [Vox] list and commands.
- Full suite: 675 tests, OK in both environments (TTS 0.22.0 and coqui-tts 0.28).

## 3.10.11 — 2026-11-21 — torchcrepe 0.0.22 accepted

3.10.10 asked for torchcrepe >= 0.0.23. In the `xtts` environment of optiplex,
`pip install` replaced 0.0.22 with 0.0.24 and broke the requirement of the
`rvc` package (0.3.5), which wants torchcrepe < 0.0.23. Version 0.0.22 has the
same `predict` arguments (`return_periodicity`, `batch_size`, `device`) and
was the one in use before.

### Fixed

- `torchcrepe>=0.0.22,<0.1` in both requirement files.

## 3.10.10 — 2026-11-21 — launchers, torchcrepe in both environments

Seen on optiplex: in the new `xtts028` environment, [Vox] with
`--device cuda` printed "torchcrepe non disponible, fallback pyin" once per
segment and ran pyin on the CPU. torchcrepe was listed as optional in
`requirements.txt`, so neither installer put it in; the `xtts` environment had
it from a hand install. The same machine had a launcher for `xtts028` and none
for `xtts`, with no way to make one short of a full `install.sh` run.

### Added

- `install.sh --launcher-only [--coqui]`: checks that the environment exists,
  then only writes `~/.local/bin/xtts-studio[-coqui]` and its menu and desktop
  entries, pointed at the folder the script is in. No conda create, no pip.
  The installer now also prints which folder and environment a launcher
  starts.
- README, [Launchers](README.md#launchers): what each launcher starts, that a
  `git pull` is enough to update it, and a command that shows the folder,
  version and lag behind GitHub of each launcher.

### Fixed

- `torchcrepe>=0.0.23,<0.1` in both requirement files and in the installer's
  import check. On a fresh coqui-tts environment pip adds only torchcrepe
  0.0.24 and resampy 0.4.3; torch stays at 2.5.1.
- `extract_voices.py`: without torchcrepe, the fallback to pyin is reported
  once per run, in English, with the pip command.

### Tests

- `test_31010_launchers.py` (9 tests). Full suite: 659 tests, OK in both
  environments (TTS 0.22.0 and coqui-tts 0.28).

## 3.10.9 — 2026-11-19 — no dependency may upgrade torch

Seen on the first `install.sh --coqui`: the environment did not import, with
coqui-tts asking for torchcodec "from PyTorch 2.9". speechbrain 1.1.2, allowed
by `speechbrain>=1.0`, requires torch >= 2.7.1, so pip replaced the torch 2.5.1
installed just before with a recent one, and from 2.9 torchaudio needs
torchcodec. 3.10.8's requirements file had been checked with its packages
installed one by one, not with `pip install -r` on a fresh environment, which
is how the installer uses it. `requirements.txt` had the same opening: a fresh
TTS 0.22 install would have upgraded torch too, and TTS 0.22 cannot load XTTS
with torch >= 2.6.

### Fixed

- Both requirement files hold `torch==2.5.1` and `torchaudio==2.5.1`. Installed
  first from the PyTorch index (2.5.1+cu121 matches), torch now stays where it
  is; a dependency that wants another one makes pip stop with a conflict
  instead of replacing it.
- Both keep `speechbrain>=1.0,<1.1`.

Checked with pip on a fresh Python 3.11 environment, torch 2.5.1 installed
first: `pip install -r requirements-coqui-tts.txt` keeps torch 2.5.1 and takes
speechbrain 1.0.3, the installer's import check passes, and the whole suite
passes in it (650 tests). `requirements.txt` resolves the same way next to
TTS 0.22.0 (torch 2.5.1, speechbrain 1.0.3).

An environment already upgraded is simplest to rebuild:
`conda env remove -n xtts028`, then `install.sh --coqui` again.

### Tests

`test_3109_requirements.py`, 4 tests: torch and torchaudio held and speechbrain
below 1.1 in both files, every line parses, a local build such as 2.5.1+cu121
satisfies the pin, the installer installs torch before the requirements. On
3.10.8's files the first two fail.

---

## 3.10.8 — 2026-11-19 — the coqui-tts fork (0.28) as a second environment

The original `TTS` package (0.22.0) is unmaintained; coqui-tts, the fork, is.
Its maintainer: no inference changes since 0.27.5, "a few minor changes" since
the original package. To find them, the project's own calls were run on both
packages with the same torch (2.5.1): TTS 0.22.0 with transformers 4.33.0, and
coqui-tts 0.28.0 with transformers 4.57.6. No model could be downloaded here,
so XTTS was built in miniature with random weights (XTTS-v2's structure:
perceiver latents, 1026 audio codes) and driven through `xtts_clone`.

### Found

- **Beam search fails on the fork.** `num_beams` > 1 stops with
  `RuntimeError: shape '[1, 1216]' is invalid for input of size 2052` (with
  XTTS-v2's sizes). XTTS gives the generation config its longest audio
  sequence (605 + 3 = 608) as `vocab_size`; transformers 4.33 sized beam search
  by the scores (1026 audio codes), 4.57 uses that `vocab_size`.
- **spacy is no longer installed** with coqui-tts, and every tool here
  generates with `enable_text_splitting=True`, which needs it.
- **six is imported but not declared**: `TTS/tts/utils/text/punctuation.py`
  (still so on the fork's main branch, 16 Nov 2026). python-dateutil 4 no
  longer brings it in, so a fresh environment fails on `import TTS.tts.models.xtts`.
- **The model comes from elsewhere**: Hugging Face, `tts-hub/XTTS-v2`
  (XTTS-v2.0.3), into the Hugging Face cache. When that download fails, the
  fork deletes `<TTS home>/tts/tts_models--multilingual--multi-dataset--xtts_v2`
  (reproduced with the download made to fail), by default the folder where
  TTS 0.22 keeps its own copy of the model.
- **The rest is the same.** The same weights and seed render the same audio
  in both, to one step of 16-bit PCM: sampling, beam search (with the fix),
  greedy and typical-p decoding, conditioning latents identical. French text
  is normalised the same (430 lines of `Prompts/` and a set of numbers,
  ordinals, times, percentages and abbreviations).

### Added

- `requirements-coqui-tts.txt`: coqui-tts 0.28.0, transformers 4.57.6, spacy,
  six, and the rest of the stack; torch 2.5.1 as in the other environment
  (below 2.9, where torchaudio needs torchcodec).
- `install.sh --coqui`: a second environment, `xtts028` (Python 3.11), with
  its own `TTS_HOME` (`~/.local/share/tts-coqui`) and `COQUI_TOS_AGREED=1`, and
  its own launcher (`xtts-studio-coqui`, "XTTS Voice Studio (coqui-tts)"). The
  `xtts` environment and its launcher are left as they are.
- `engine_ab.py`: `render` a voice preset in each environment (its `{}` block
  and clone references, four sentences it was not tuned on, three seeds, raw
  XTTS), then `compare` the two folders: same weights (a fingerprint of every
  tensor), same audio, or not, with ECAPA identity and the blind listening
  command when they differ.
- `xtts_clone.engine_versions()`, `engine_label()`, `check_engine()`: the
  optimiser, comparator, validator and generator print the XTTS package in
  use (`[*] XTTS engine: coqui-tts 0.28.0 (transformers 4.57.6, torch 2.5.1)`)
  and stop before loading the model when spacy is missing.

### Fixed

- `xtts_clone.generate` gives beam search the number of audio codes the head
  scores when they differ from the generation config's `vocab_size`. On
  TTS 0.22 it changes nothing (beam search already worked there).

### Tests

`test_3108_coqui_tts.py`, 17 tests: the beam workaround on a stand-in model;
the engine names and the spacy check; the tiny XTTS through the real library
(conditioning, a seed rendering the same audio again, beam, greedy and
typical-p decoding); `engine_ab.py` with XTTS simulated (render, a preset,
same audio, other audio, other weights, identity, bad input); `install.sh`
with conda, pip and python simulated (`--coqui` and the unchanged default);
the two requirement files. The three library tests need torch and an XTTS
package and are skipped otherwise. With 3.10.7's `xtts_clone`, the beam test
fails on coqui-tts with the RuntimeError above. Whole suite: 646 tests, all
passing on a virtual display in three environments: Python 3.11 without
torch (3 skipped), TTS 0.22.0, and coqui-tts 0.28.0 (34 to 37 skipped without
a display). `engine_ab.py render` was also run in the last two with the tiny
model: 639 tensors identical, 12 renders identical.

---

## 3.10.7 — 2026-11-18 — gcl s auto stops at Keep s for clips to be curated

Seen on the first run with three clips (9.9, 9.9 and 14.7 s, Curate and
Re-curate ticked, Keep s 20): **auto all** set gcl s to `20 30 35`. It added up
the clips (34.5 s), whereas curation keeps 20 s of them in all; the
optimiser then rendered `gpt_cond_len` 30 and 35 for nothing, both reported
as `= same audio as [C 1]`, since at 20 the GPT conditioning had already read
all of it. The conditioning budget counted them (51 instead of 49). The
run's result is not affected: with 20 s of audio, `gpt_cond_len` 30 or 35
gives exactly the conditioning of 20, so whichever wins, the clone is the
same; only the renders spent on them were lost.

### Fixed

- `search_plan.pipeline_voice_audio` gives each voice its audio in all
  (`total`: Keep s for clips curated together, the files' sum otherwise), and
  `gpt_readable_seconds` caps what the GPT conditioning can read at it; the
  [Auto] tab's gcl s auto uses it. The reported run now gets gcl s `20` and a
  budget of 49. Clips taken as they are, existing curated clips and one-file
  voices give the same values as before.

### Tests

`test_3107_curated_clip_gcl.py`, 3 tests: the audio in all and what the GPT
can read for clips to curate, clips as they are, reused curated clips and one
file; the reported run in the [Auto] tab (Keep s 20, Max reference s 15, gcl s
`20`, Chunk lengths, a budget of 49, and `20 30 35` once curation is off). On
3.10.6 all three fail, the tab one with `'20 30 35' != '20'`. Whole suite on
Python 3.11: 629 tests, all passing on a virtual display with a window
manager (34 skipped without one).

---

## 3.10.6 — 2026-11-17 — one voice from several clips of the same speaker

Asked from use: XTTS-v2 takes a list of reference files, and three or four
clean clips of 6 to 10 s are said to clone better than one long file. The
[Curation], [Optimiser] and Meditation tabs already took several files per
voice, but the pipeline did not: `--voice` took exactly one file and a
language, and two paths on a row of the [Auto] tab were read as one path
("Pick a reference first.").

### Added

- **`xtts_pipeline.py --voice WAV [WAV ...] LANG`**: one voice from one
  reference or from several clips of the same speaker, the language last
  (`--voice lea_1.wav lea_2.wav lea_3.wav FR --voice john.wav EN`). With
  several clips:
  - **curation** scores the windows of all the clips against one centroid
    and keeps Keep s *in all*, one `<clip>_curated.wav` per clip. A clip with
    less than 2 s left is dropped and the run says so; a clip shorter than
    the 4 s window has no window and is dropped too. Existing curated clips
    are reused unless Re-curate is ticked, as for one file;
  - **XTTS gets the clips as separate references**: one speaker embedding
    per clip, averaged, and the GPT conditioning reads them end to end. Each
    clip is cut to Max reference s on its own, so four 10 s clips are read in
    full with Max reference s 10. The optimiser's C4 stage tries all of them,
    each one alone and every pair (with four clips or fewer), and the winning
    set goes to the tone fit and into the preset (`# Clone references`);
  - the analyser and the tone fit read **the clips joined** in one file,
    `<first clip>_clips.wav` (0.2 s of silence between them, mono, at the
    first clip's rate): the preset's `# Reference` and the blind A/B command
    name that file;
  - the recap and the preset's *Curation* section list the clips and those
    kept.
- **[Auto] tab**: a voice row takes several files. **...** now opens a
  multi-selection and *adds* to the row (a row is cleared by hand); paths
  typed with spaces between them are read as several files when they all
  exist or all end in an audio extension, as everywhere in the studio
  (` ; ` always separates). The readout under a row of clips gives the
  number of clips, their total and shortest/longest length, the voiced share
  and the usable seconds, and warns about a clip shorter than the curation
  window, a Keep s larger than the clips hold together, and very quiet
  clips.
- `curate_reference.py --outputs WAV ...`: one output per reference, the
  selection shared; the files written are printed on a line
  `CURATED_JSON: [...]`. `-o` (all references in one file) is unchanged.

### Changed

- **The autos count what XTTS reads of every clip** (`search_plan.py`,
  `pipeline_voice_audio`): Max reference s is set by the longest clip (XTTS
  cuts each file on its own), Reference lengths by the voice whose longest
  clip is shortest, gcl s by what the voice with the least audio gives, its
  clips end to end, each cut to Max reference s; Chunk lengths follow. The
  conditioning budget counts the C4 stage (`reference_set_count`, the
  optimiser's own count: 3 sets for 2 clips, 7 for 3, 8 for 4) and the
  candidates of the winning set: three 8 s clips taken as they are give
  Max reference s 8, gcl s `20 24` and a budget of 49 (34 for one file).
- A row whose path cannot be found now says `[ERR] Not found: …` (with a
  hint about ` ; ` when the path holds spaces) instead of "Pick a reference
  first.", and the run refuses the same file twice on one row.

### Tests

`test_3106_multi_clip_voice.py`, 30 tests: the `--voice` syntax; the C4 count
against `xtts_optimize._reference_sets` for 1 to 9 clips; the audio each voice
hands XTTS (one file unchanged, clips as they are, clips to curate, curated
clips reused or not); the budget with clips, checked by running the
optimiser with its models simulated on three clips (no conditioning stage
cut); the curation of several clips with an ECAPA stand-in (each file keeps
its own clip's audio, another speaker and a clip shorter than the window are
dropped, Keep s is the total, the excess comes off the longest clips, the
command line, the checks); the joined file; the pipeline with stand-ins for
its four tools (what each tool receives, reuse and `--recurate`,
`--no-curate`, a one-file voice beside a clip voice, the preset, refused
voices); the [Auto] tab with fake widgets (the run command, the reported
space-separated paths, the autos, Keep s and the readout, `...` adding
files, missing and repeated files) and with real Tk widgets on a display.
On 3.10.5, 29 of the 30 fail; the one that passes checks that curation into
one file is unchanged. The [Auto] harness of
`test_budget_plan_regressions.py` now also loads `split_paths`, which the
tab uses. Whole suite on Python 3.11: 626 tests, all passing on a virtual
display with a window manager (34 skipped without one).

---

## 3.10.5 — 2026-11-09 — the type chosen when saving, and the prompt's folder

Reported from use: in the studio's file chooser, a name saved without an
extension did not take the type selected in the list; and Save / Save as of
the prompt did not open in the right folder.

### Fixed

- **Save used the caller's default extension, never the selected type.**
  `studio_file_dialog.py` added `defaultextension` to a name typed without an
  extension, whatever type was picked in the list, and the list always started
  on its first type. Now:
  - an extension typed in the name is kept when it is one of the dialog's
    types (any of them, whatever type is selected): `séance.wav` stays WAV
    with MP3 selected;
  - a name without one gets the extension of the type selected in the list;
    with "All" selected, the caller's default extension, as before;
  - a suffix that is none of the types is part of the name: `prise.v2` with
    MP3 selected is saved as `prise.v2.mp3`;
  - picking another type with the mouse changes the extension shown in the
    name at once (`séance.wav` → `séance.flac`), so what is shown is what is
    saved;
  - the list starts on the type of the proposed file name, else on the type
    of the caller's default extension (the Meditation tab's **Format** list,
    the `.wav` of a Brainwave export, ...), else on the first; a
    `typevariable` still wins and is still updated.
  The overwrite question is asked about the final name.
- **The prompt editor opened the chooser anywhere.** Open, Save (of a new
  prompt) and Save as passed no folder, so the chooser went back to the last
  folder used for a `.txt`, or to the folder the studio was started from. They
  now open in the folder of the prompt being edited, else in `Prompts/`
  (created when missing); Save as proposes the current file name. The
  *Annotated prompt (.txt)* field of the alignment tab opens in `Prompts/` too.
- **Meditation tab:** the **Format** list follows the extension of the output
  name (chosen in the chooser or typed), since that extension is the one
  written at Run. A project loads its format before its output name, so the
  two agree.

### Tests

`test_3105_save_type.py`, 17 tests: the naming rule without a display (no
extension, typed extensions of any listed type, unknown suffixes, "All", the
change of type, the starting type), the real chooser on a Tk root (a type
picked through `<<ComboboxSelected>>` is the one saved, a typed extension
wins, the name follows the type, the caller's format and a `typevariable`
set the starting type, the overwrite question names the final file), and the
Meditation tab itself: Open / Save / Save as of the prompt open in `Prompts/`
then in the folder of the loaded prompt with its name proposed, the Format
list follows the output name, and the reported case end to end (Format
`mp3`, FLAC picked in the chooser, `ma séance` typed → `ma séance.flac`,
Format `flac`). On 3.10.4 the file gives 16 failures out of 17. Whole suite on
Python 3.11: 596 tests, all passing on a virtual display with a window
manager (33 skipped without one).

---

## 3.10.4 — 2026-11-05 — a file chooser of the studio's own

The zenity chooser of 3.10.2 kept the GUI alive, but on a GNOME/Wayland desktop
its window still belongs to another program, so the desktop could put it
behind the GUI. XTTS Studio now uses its own chooser, built in Tk/ttk
(`studio_file_dialog.py`, standard library only), for open, open several,
save as and choose a folder, in every tab including the embedded Brainwave
tab. It is a child window of the GUI: no foreign window, no stacking or focus
problem on any desktop.

### Added

- Columns Name, Type, Size, Modified, sorted by a click on a heading, folders
  first; search in the current folder; file-type filters and hidden files;
  editable path bar, back, forward, parent, refresh; shortcuts to the project
  folders and personal favourites; new folder.
- Large folders are scanned in the background and listed in batches; Tk
  timers keep running.
- Selecting an audio file shows its duration, sample rate and channels (WAV
  read directly, other formats through ffprobe when installed); **Listen**
  plays it with ffplay (aplay as a fallback for WAV), stopped on any change of
  selection or folder and when the chooser closes.
- Save keeps an extension typed in the name; when the default extension is
  added, the overwrite confirmation is about the final name.
- Favourites, window size and last folders are kept in
  `~/.config/xtts_studio/file_dialog.json` (or under `$XDG_CONFIG_HOME`).

### Changed

- zenity is no longer used by XTTS Studio. `brainwave_studio.py` started on its
  own keeps Tk's standard dialog.

### Tests

`test_3105_ttk_file_dialog.py` and the adapted `test_3102_file_chooser.py`:
30 tests, 18 of them on real Tk windows (modality, Escape, re-entry, an
editor's grab restored, background scan, multiple names with spaces, braces
and `|`, extension and overwrite on save). Whole suite on Python 3.11: 579
tests, all passing, on a virtual display with a window manager and on the
author's machine.

---

## 3.10.3 — 2026-11-03 — Brainwave Studio: music played once, session crossfade

Reported from use: a phrase put as the music of three segments (a sentence
that resonates, repeated at −6 dB steps) started again before the first
segment had ended, because the engine loops a segment's music when the file
is shorter than the segment. The workaround was to pad the file with silence.
The crossfade (2 s) and the fades (3 s) were also fixed in the GUI, so the
second phrase started 2 s early, inside a fade-in.

### Added

- **`"music_loop": False` on a segment** plays its music once, then silence.
  Default `True`, as before, and only written to the `.seg` when `False`. In
  the GUI, a **Loop** box next to the segment's music; selecting a segment
  restores it, *Update* keeps it with the music it keeps. It applies to the
  three render paths: the streamed export, the in-memory session and the
  single-segment preview. A non-boolean value is refused.
- **Session crossfade and fade.** Two fields under the segment list,
  **Crossfade (s)** and **Fade (s)**, defaults 2 and 3, used by *Play session*,
  *Generate* and the session total and offsets (the global music under a
  segment starts where it will be in the session). Saved as a last line
  `session = {"crossfade": 0, "fade": 0.5}`, only when they differ from the
  defaults, so a `.seg` without it reads as before and older versions ignore
  the line. Loading a `.seg` sets them; adding one to a session keeps the
  current values. A negative value is refused; a field left empty while typing
  uses the default.

### Measured

A 6 s voiced phrase (MP3) as the music of three 15 s segments at levels
0.065 / 0.0325 / 0.0163, `"music_loop": False`, crossfade 0, then 10 s of
isochronic bed alone: the session lasts 55.0 s, the phrase is heard from 0.0,
15.0 and 30.0 s, once each, at −40.6, −46.3 and −52.2 dB (steps of −5.7 and
−5.9 dB), and nothing above the bed's floor in the last segment.

### Tests

`test_3103_segment_music.py`, 17 tests. The engine ones count the clicks of a
1 s file in the rendered session: by default it comes back every 0.95 s (the
seam blend), with `music_loop` off it plays once; with crossfade 0 three 3 s
segments give exactly 9 s and clicks at 0.1, 3.1 and 6.1 s; with the old 2 s
the second click falls at 1.1 s, at 5 % of its level; the in-memory render and
the preview agree. The `.seg` round trip, the defaults that write nothing and
the refused values are checked, and on a real Tk root: loading a `.seg` sets
the fields and the Loop box, saving writes them back, the total follows the
crossfade, and *Update* keeps the flag of kept music. On 3.10.2 the file gives
7 failures and 8 errors. Whole suite on Python 3.11: 557 tests, all passing on
a virtual display (13 skipped without one).

---

## 3.10.2 — 2026-11-01 — the meditation output format, and the file chooser

Reported from use: a meditation saved as `name.mp3` came out the size of a
WAV; a name chosen in the save dialog without typing an extension gave a file
without one, whatever file type was selected; and since the chooser became
zenity, its window could open behind the GUI, the GUI stayed frozen until it
was found and closed, and at times it opened twice in a row.

### Fixed

- **The generator always wrote WAV.** `guided_meditation_generator_v23.py`
  ended with `export(output_file, format="wav")`, so an `.mp3`, `.flac` or
  `.ogg` output was a WAV file under that name, and `--mp3-bitrate` /
  `--mp3-mode`, which the GUI always passes, were parsed and never used. The
  format now follows the extension: WAV, MP3 (CBR at the bit rate asked for,
  or VBR on LAME's `-q:a` scale, mapped as in `extract_voices.py` and the
  Video tab: 128 → 6, 160 → 5, 192 → 4, 256 → 2, 320 → 0), FLAC, or OGG
  Vorbis. Measured on a real export: a 4 s MP3 is less than a quarter of the
  WAV, and the CBR bit rate is the one asked for within 5 %.
- **The output name is checked before the synthesis**, not after it: a name
  without an extension gets `.wav` (it used to be written without one, so
  nothing could open it by name) and an extension the generator cannot write
  (`.m4a`, ...) stops at once, with the list of those it can.
- **Save dialogs did not add the extension.** zenity, which replaces Tk's
  dialog when it is installed, neither adds the extension of the selected
  filter nor says which filter was selected, and `browse_file` passed no
  default extension. A save field with a single file type now gets that
  extension. The Meditation output accepts four, so the tab has a **Format**
  list (`mp3` by default, saved in `.med` projects): it is the extension added
  by Browse and by Run to a name without one. An extension typed in the name
  wins over the list.
- **Video tab:** a name without an extension made ffmpeg fail ("unable to
  choose an output format"); it now gets `.mp3`, the first type of the field.
- **The zenity chooser froze the GUI and could open twice.** It was run with
  `subprocess.run`, which blocks Tk's event loop for as long as it is open: the
  GUI stopped redrawing, and clicks made on it meanwhile were queued and
  replayed when the chooser closed, so a Browse click opened it again. Any exit
  code other than 0 or 1 (window closed by the window manager) also fell back
  to Tk's dialog, a second chooser. Its window can open behind the GUI
  (focus-stealing prevention), and zenity 4 cannot be attached to a parent
  window: its `--attach` "does nothing". Now zenity runs while Tk keeps
  processing events; a small modal banner takes every click until it closes
  (nothing replays, nothing else can be started) and offers **Show it** (lowers
  the GUI again) and **Cancel** (stops the chooser); the window the click came
  from is lowered while the chooser is open and raised afterwards; a second
  chooser cannot open while one is; and only a zenity that fails at once
  (within 0.5 s, not cancelled) falls back to Tk's dialog.

### Tests

`test_3102_file_chooser.py`, 8 tests, on a real Tk root with a stand-in
zenity (exit code and delay chosen) and with the real zenity 4 when present:
the GUI keeps running while the chooser is open, the banner holds the grab
and disappears afterwards, a second chooser returns at once, a window closed
by the window manager is a cancel and opens no Tk dialog, a zenity failing at
once still falls back to Tk, and Cancel stops the chooser. On 3.10.1, 5 of
them fail and the real-zenity one never returns (the GUI loop is blocked). On
a virtual display with a window manager (Openbox) and the real zenity, the
stack during the chooser is, bottom to top: GUI, banner, chooser. Focus
stealing prevention itself (Cinnamon's Muffin) could not be reproduced here.

`test_3102_output_format.py`, 15 tests: the real export through pydub and
ffmpeg for each extension (container and codec checked with ffprobe), the
CBR bit rate, the VBR scale, the name checks, `main()` handing the MP3
settings to the export and refusing a bad extension before any synthesis,
and the GUI helpers (extension of a single-type field, Browse reading the
Format list at click time, the zenity name). On 3.10.1 the same file gives 5
failures and 17 errors. Whole suite on Python 3.11: 540 tests, all passing on a virtual display; the
8 chooser tests are skipped without one.
The tab itself was also driven on a virtual display: Browse offers `.mp3`,
then `.flac` once the list says `flac`; Run turns `/o/flûte` into
`/o/flûte.flac` and refuses `.m4a` without starting.

---

## 3.10.1 — 2026-10-30 — a review of 3.10.0 (ChatGPT): two defects, both confirmed

ChatGPT reviewed 3.10.0 (`XTTS_3.10.0_corrige.zip`) and reported two
reproducible defects. Both are real, in code written for 3.9.0 and 3.10.0, and
both were reproduced here before and after the fix. Its two corrections are
kept as written; this release adds what its own tests left unchecked.

### Fixed

- **`--fidelity` overwrote what the command line said.** Its help text and
  [FIDELITY.md](FIDELITY.md) promised that every value given explicitly is kept,
  but `--objective`, `--audio-objective` and `--optimise-audio none` were
  replaced by the profile (`both`, `fidelity`, `de`), and `--optimise-audio none`
  with a small `--optimise-budget` stopped on the budget check of the search it
  had just switched back on. Each is now kept, as `--option value` and as
  `--option=value`. The GUI never passes `--fidelity` (its *Fidelity setup*
  button sets the fields), so only the command line was affected.
- **A small slowdown reused the pitch track of the wrong render.** The timbre
  meter of the `[]` search tracks the pitch once and reuses it on every
  candidate whose length is the baseline's, or longer by at most 125 ms (the
  tail of a reverb). A slowdown of 1 % turns 8 s into 8.08 s: inside that window
  although every vowel has moved. On a synthetic voiced signal of 8 s, a
  speed of 0.99 read a centroid 86 Hz higher than the same file measured from
  scratch, which is 0.127 on the timbre score (its scale is 300 Hz); 0.995 read
  12 Hz lower; 0.98 was outside the window and exact. The comparator now
  passes the speed of the block that produced each file (the trials and the
  checking sentences alike) and measures a candidate whose speed differs from
  the baseline's from scratch, at the cost of about a second of pitch tracking
  per such render. Colour-only changes keep the fast path. It concerned
  `--audio-objective identity` with `--objective timbre` or `both` and speed
  free (`--search-all-fields`, or *Include speed, pan and limiter*): the
  `fidelity` search measures every render by itself and never used this cache.

### Added

- **Abbreviated option names are refused by `xtts_pipeline.py`.** `--fidelity`
  decides what you chose by reading the option names on the command line;
  argparse also accepts `--obj identity` for `--objective`, which the profile
  then overwrote without a word. A shortened name is now an error.
- `test_3101_regressions.py` (7 tests): the explicit values of the other
  profile settings (weights, EQ limit, beam width, joint sampling, both budgets),
  the refusal of abbreviations, and the speed routing on a real pitch track.
- `fidelity_vs_timbre.py`, the benchmark behind the figures of
  [FIDELITY.md](FIDELITY.md), so that they can be checked. ChatGPT could not
  reproduce them because its archive does not hold the recordings; they are
  `Voices_Cloning/` in the repository, and re-running the script gives the
  same numbers (area under the curve 1.000 against 0.988; standard deviation
  0.031 against 0.133; a +4 dB high shelf at 2.2 against 0.6; a 6 kHz low-pass
  at 4.0 against 0.2).

### Checked

- ChatGPT's 8 tests (`test_3100_review_regressions.py`) fail on 3.10.0 as it was
  (7 failures, 5 errors counting sub-tests; the eighth is a non-regression) and
  pass after its corrections.
- A mutation check of the rules touched (each broken in turn, the new tests must
  fail) killed 17 of 18 mutants; the survivor measures the baseline of a
  checking sentence the slow way, which gives the same score and only costs
  time. Against ChatGPT's tests alone, 4 of the first 14 mutants survived (3
  once the older fidelity and budget tests are counted): no test covered the
  explicit weights and EQ limit of the profile, nor its beam width, joint
  sampling and conditioning budget.
- The whole suite: 502 tests on 3.10.0, 510 with ChatGPT's corrections, and
  517 here, with librosa, soundfile, pydub, parselmouth and tkinter present.
  ChatGPT's 51 skipped tests were skipped for want of those libraries.
- Not checked: no real XTTS, Whisper or ECAPA model was run, and nothing was
  listened to. These two defects made the `[]` search measure the wrong thing in
  one configuration and ignore an option in another; fixing them does not make a
  clone sound closer.

---

## 3.10.0 — 2026-10-30 — 3.9.0 plus ChatGPT's fidelity patch, without its two traps

ChatGPT wrote a fidelity extension on top of 3.8.1 (`XTTS_3.8.1_fidelite.zip`)
while 3.9.0 was being built. Laid over 3.9.0 it would have replaced the `[]`
search of 3.9 and lost its early stop, its timbre breakdown and their tests, so
3.10.0 merges the two histories (three-way, against 3.8.1). The conflicts were
resolved by hand in `audio_parameter_search.py`, `voice_comparator.py`,
`xtts_pipeline.py` and `xtts_studio.py`; the other files merged cleanly and
were read afterwards. The guide that came with the patch is rewritten in
English as [FIDELITY.md](FIDELITY.md).

### Added (ChatGPT's work, kept)

- **A new `[]` search target, `fidelity`** (`--audio-objective fidelity`). The
  score is half the ECAPA cosine and half an acoustic score of the voiced
  speech: envelope, pitch, a periodicity measure (not the Praat HNR),
  sibilance, dynamics and the level of the quiet passages, in
  `voice_fidelity.py`, NumPy and SciPy only. Up to `--audio-finalists` (3)
  candidates are checked on three other sentences by a paired decision: a mean
  gain above `--audio-min-gain` (0.005) and one paired standard error, no
  sentence losing more than 0.02, identity within tolerance, no rise of the
  word error rate (0.02), of the ASR score (0.03), no change of the detected
  language, no added clipping. A last reserved sentence is rendered for
  diagnosis and ranks nothing. It is the default of the pipeline and of the
  tabs when an audio search is on.
- **Three optional trailing `{}` fields**, positions 18 to 20:
  `speaker_ref_len` (a cap of its own for the speaker embedding, through a
  second call of the public API), `ref_trim_db` (silence cut at the edges of
  each reference, on the CPU) and `typical_p`. A block that does not use them
  keeps its 17 positions, and old blocks read as before. The settings module,
  the clone and generator engines, the validator, the optimiser, the
  comparator and the [Val] tab all carry them.
- **The optimiser searches them**: `--advanced-conditioning` adds stages C4b to
  C4d (`--speaker-ref-lens`, `--ref-trim-dbs`), and `--joint-sampling N` adds
  S5, a Sobol search of `temp`, `rep_pen`, `top_k`, `top_p` and `typical_p`
  whose two best candidates are compared with the current setting on the same
  three seeds.
- **`--fidelity`** (and the [Auto] button *Fidelity setup + auto budgets*) sets
  the options above, the `de` audio search, an EQ limit of 8 dB and the budgets
  in one go; every value given explicitly is kept. `--eq-limit` was a
  Comparator option only; the pipeline and the [Auto] and [Cmp] tabs have it now.
- Files: `*_tone.wav` (the tone fit alone), `*_audio_holdout<n>_*.wav` and
  `*_fidelity_unseen_*.wav`, and `render_blocks` in the search report, which ties
  each render to its `{}` and `[]`.

### Corrected in the patch

- **A refused search dropped the tone fit.** Its baseline was the input `[]`,
  so when no finalist passed, the pipeline delivered the block the user started
  from and the EQ fit that had just been computed was lost, where the 3.9
  search, on a refusal or a failure, keeps it. The baseline is now the tone fit,
  in the search and in the diagnostics, and it is what comes back when nothing
  is proven better. The input `[]` and a neutral block (EQ, filters, noise
  reduction, compression, de-esser, reverb and gate at zero) are scored as
  they stand and compete with it as finalists, so a tone fit that hurts cannot
  shelter behind itself.
- **The shortcut and the button freed speed, pan and limiter.** `--fidelity` and
  *Fidelity setup* turned `--search-all-fields` on, and with it the pace of a
  meditation, a pan and a limiter became things an acoustic score could
  "improve". Neither ECAPA nor the profile can judge them (3.7.3 held them for
  that reason). They stay held unless you ask: the box and the flag are unchanged
  and are honoured when given. The anchors respect that too: a held field keeps
  the tone fit's value in every block the search scores.
- **Two selectors in [Cmp].** The tab had 3.9's *Search target* menu and, beside
  it, an *Audio objective* menu. There is one menu now: `fidelity` (the
  default), `identity`, `timbre`, `both`; it is sent as `--audio-objective` plus,
  for `timbre` and `both`, `--objective`, and only to a search that runs. [Auto]
  and the pipeline likewise send `--audio-objective` only when an audio search
  is on, and `--objective` only to the `identity` search, since the fidelity
  search would ignore it.
- **`typical_p` did not reach the hold-out sentences of the 3.9 search.** The
  patch knew nothing of that search, and the merge left its generation without
  the new field: a candidate would have been judged on another sampling than the
  one delivered. Every generation of the comparator, the optimiser, the
  validator and the generator now carries it (a test reads the sources for it).
- **The dedicated final sentence** (`final_check_texts`) is taken only when the
  fidelity search ran; the 3.9 search and a run without a search keep the
  sentence they had.
- Small: when a block the joint search ends on is also an anchor, the report
  names the anchor (`anchor: neutral []`) rather than "pruned joint search"; the
  report name `fidelity_v1` is one constant, shared with `voice_fidelity`.

### Behaviour changes to know about

- With an audio search on, the pipeline and the tabs now use the **fidelity**
  search unless told `--audio-objective identity`. `--objective both` no longer
  steers the `[]` search by itself (it still steers the `{}` search): add
  `--audio-objective identity` to get 3.9's. The Comparator's own default stays
  `identity`, so an old call to `voice_comparator.py` runs the search it ran.
- A search is off by default as before; nothing here turns one on without
  `--fidelity` or an explicit choice.

### Not changed, on purpose

- The weights and scales of the acoustic score are the patch's. On the four
  reference voices of the repository (three 12 s excerpts each) the score put
  every pair of excerpts of one speaker above every pair of two speakers (area
  under the curve 1.00, against 0.988 for 3.9's timbre score), varied less
  within a speaker (standard deviation 0.031 against 0.133), and reacted to
  what a post-processing chain does: a +4 dB high shelf moves it by 2.2 of those
  standard deviations (timbre: 0.6), a 6 kHz low-pass by 4.0 (timbre: 0.2). That
  is a measure of the measure, not a proof that the clone it prefers sounds
  closer.
- S5 compares its finalists with the current setting on matched seeds. In a
  simulation where every setting has the same true score, with a draw-to-draw
  spread around 0.03, it adopted a candidate in about 3 to 7 % of the runs; the
  other stages of the optimiser keep their own `--adopt-alpha`.
- The 3.9 search, its early stop and its timbre breakdown are untouched.

### Not measured

No real XTTS, Whisper or ECAPA model was run for this version, on any voice,
and nothing was judged by ear. The tests use synthetic signals, real signal
processing and stand-in models. Whether the fidelity search finds, on your
voices, a block that is better by ear and that other sentences confirm, is not
known until a real run says so: compare the `*_tone.wav`, `*_base.wav` and the
final clone blind, on sentences the search did not use.

### Tests

- **85 new tests (502 in all; 3.9.0 had 418)**: 77 in `test_fidelity_regressions.py`
  (the patch's 28 and 49 added here) and 8 in `test_bracket_criterion_regressions.py`.
  One test of 3.9.0, the one on the old menu, is replaced by the one on the new
  menu. The 57 added here cover: the tone fit as the baseline, the anchors, the
  report and its names; `typical_p` on every generation (a test reads the sources
  of all the scripts); the two `[]` searches driven end to end through
  `voice_comparator.main()` on real signals, with the model, the speaker encoder
  and the ASR replaced; the options each search receives from the pipeline and
  the tabs; and, on both sides of its value, each number stated above for the
  paired decision, each part and weight of the acoustic score, the guards of the
  fit, and the choice of finalists and of the winner.
- **Checked by putting each rule back wrong**, one change at a time, with the whole
  suite as judge: 103 changes in three series (41 on the rules of the merge, 53
  on the decision, the score, the selection and the validation, 9 on 3.9 rules
  that the merge moved). **25 passed unnoticed** and were closed with a test.
  Four were in the first series: the neutral block keeping its de-esser, the
  dedicated sentence taken with the search off, the pipeline not handing the
  used sentences to the Comparator, the bar worded as the identity search's.
  Twenty-one were in the second, where the patch's tests had only used gross
  faults (a word error rate rising by 0.3, not by 0.03): the margins of 0.02,
  0.03 and one standard error, the identity and per-text limits, the guards of
  the fit, the weights of the score, the ASR transcription of the candidate and
  a failed search delivering the input `[]` were pinned by nothing. Two changes
  are equivalent to the code (`adopted=bool(winner)` against `bool(eligible)`,
  and a re-render of a scratch file that nothing reads afterwards), so no test
  can tell them apart.
- The 95 changes of the 3.9 series whose anchors still exist were run again on the
  merged code: 93 are noticed. The two others are not noticed on the 3.9.0 tree
  either (checked): the checkpoint's `len(gains) == 2` (equivalent, as 3.9.0
  says), and the `'terms' in data` test on the timbre line, behind which the
  recap and the preset section already tolerate a malformed timbre.
- **Not checked that way**: the joint sampling (S5), the conditioning stages C4b
  to C4d, `compute_latents` and `format_block`, which rest on the patch's own
  tests, and the real models, which no test uses.
- A defect found by a test while it was written: the anchors bypassed the held
  fields (corrected above). Two traps of the harness, kept in mind by the
  comments: every test that drives `comparator.main()` must keep real timbre
  analysis out (`tone_tests.no_real_timbre_analysis()`, or librosa imported
  under a stand-in aborts the process), and a stand-in encoder must accept a
  path as well as an array.
- Run on five interpreters: Python 3.11 with every optional library, 502 tests,
  all pass; Python 3.11 and Python 3.10 with fewer, 502 run, 28 skipped, all
  pass; Python 3.13 in two environments, 460 run, none fails, and the 42 tests
  of `test_complements_regressions.py` are not run there because those two lack
  tkinter, as before.

---

## 3.9.0 — 2026-10-30 — the `[]` search scores what the `{}` search scores, and stops when it cannot pay

3.8.1 left one thing alone, which ChatGPT's last review also pointed out: the
criterion of the `[]` search is still ECAPA identity alone. The logs of a real
voice show what that costs. Every one-factor trial moved ECAPA by 0.004 or less (below
its own noise), except a noise gate at −30 dB: +0.054 on the sentence of the
trials, −0.003 on a held-out one. The tolerance was 0.0345, the adoption bar
0.0689; about 240 evaluations then went to a joint refinement of that one
sentence, and the candidate was rejected on two others. Meanwhile the `{}`
search, with `--objective both`, scored a timbre of about 0.30 whatever it
changed, and nothing said which of its three terms cost.

### Changed

- **The `[]` search can score the timbre.** `--objective identity|timbre|both`
  (default `identity`, as before) is now also what `--optimise-audio`
  maximises: `timbre` is the timbre score of the `{}` search (pitch,
  brightness and HNR of the voiced frames against the whole reference,
  `1 / (1 + distance)`, 0 for a render with no measurable voice) and `both`
  is its mean with ECAPA. The accent is not scored: effects do not change
  what is said. The pipeline forwards its `--objective` to every comparator
  run when the search is on, so the [Auto] tab's Resemblance (`both`) covers
  the `[]` too; the Comparator tab has a *Search target* menu (`identity`
  unless changed). When the reference timbre cannot be measured (no librosa
  or parselmouth, no voiced audio) the search says so and scores ECAPA alone.
- **The tolerance is in the units of the score.** The pruning tolerance is
  the spread of the searched score between the two halves of the tone-fitted
  render; the screening's ECAPA tolerance is not reused when a timbre is in
  the score. The adoption rule is untouched: positive on both other
  sentences, a mean above `max(0.02, 2 x tolerance)` and above 40 % of the
  gain on the fitting sentence, now in the units of the same score.
- **The pitch is tracked once.** Tracking the pitch is the slow part of a
  timbre measure: 0.35 s for the whole measure of a few seconds of speech,
  0.14 s without it. The EQ, the filters, the gate, the noise reduction, the
  pan and the level do not move the pitch, so the tone-fitted render is
  tracked once and each candidate is measured against that voicing, within
  0.0005 of a full measure for every `[]` field on a synthetic voice. A
  candidate not laid out in time like the baseline (a speed change, with
  `--search-all-fields`; a reverb adds 80 ms at the end and still counts as
  aligned) is measured from scratch.
- **The search stops when it cannot pay.** After the one-factor trials and
  the anchored sweeps (about 70 to 80 evaluations) and before the joint
  refinement, which takes the rest of the budget: if the best change gained
  less than the pruning tolerance, the pruning would revert all of it, so the
  search stops and keeps the starting block; otherwise the best candidate is
  checked on the two other sentences, and the refinement runs only if both
  gain and their mean reaches half the adoption bar. The other sentences are
  generated at that point, once, and the checkpoint's validation is the
  report's when the search stops there. The final rule is the same, so this
  saves evaluations; it does not create gains. A search with nothing to
  refine no longer generates the other sentences at all.
- **The timbre, term by term.** The Comparator prints, for the final clone,
  pitch, brightness and HNR against the reference (value, gap, cost), the
  largest cost, what in the studio can move it, and the timbre score of the
  raw render, of the base `[]` and of the final one. The pipeline's recap
  carries one line of it, the preset file a *Timbre* section, and the
  *Audio search* section says which objective was used and where the search
  stopped. `timbre_report.py REFERENCE.wav CLONE.wav [...]` prints the same
  for any WAV already on disk, with no model and no GPU.

### Not changed, on purpose

- **No pitch field in `[]`.** The breakdown comes first. In the logs a timbre
  of 0.30 is a distance of about 2.3, of which the HNR gap (about 1.6 dB)
  explains roughly 0.55; pitch and brightness hold the other 1.8, and which
  of the two it is has not been measured. If it is pitch, nothing in `[]`
  can help and a pitch field is the next step; if it is brightness, the EQ
  bound `--eq-limit` (4 dB, there to stop drift) is what limits.
- Noise reduction hardly moves the Praat HNR (+0.2 to +0.6 dB at its
  strongest), and compression and de-essing can only reduce, so the HNR term
  has no knob in `[]`.
- The zero-shot ECAPA ceiling of XTTS (about 0.67 to 0.72) is untouched. A
  trained RVC model is the structural way past it.

### Not measured

All of this was tested on synthetic voices and a stand-in encoder. Whether
`both` finds, on a real voice, a block that is better by ear and that other
sentences confirm, is not known until a real run says so. Run
`timbre_report.py` on the Vivienne WAVs first: it says which term to work on.
Listen to the renders blind.

### Tests

- **72 new tests (418 in all)**, in `test_bracket_criterion_regressions.py`:
  the breakdown and its wording, the measure (array and file, the meter
  against a full measure, the alignment window), the early stop (both rules,
  with and without the checkpoint), the criterion and the tolerance in the
  comparator, the other sentences generated once, the pipeline (forwarding,
  the recap, the preset sections, malformed lines), the Comparator tab driven
  with stand-in widgets, and `timbre_report.py`.
- Two defects of the test setup were found on the way and fixed. The
  comparator harness imported librosa under a stand-in `soundfile` in three
  modules, and a library first imported under a stand-in is imported a
  second time afterwards: its native extension aborts the process. The
  harness now keeps real audio analysis out of these runs. And a test module
  importing a test class by name runs its tests twice; modules are imported
  instead.
- Checked by breaking each rule, one at a time: 97 changes in two passes. The
  first pass, of 77, missed twelve. One is equivalent (the checkpoint also
  requires `len(gains) == 2`, and the search always has exactly two other
  sentences). One was a length check that the alignment window made
  redundant, and was removed. The other ten were holes in the tests, nine in
  code new in 3.9 and one older: the adoption rule's 40 % of the fit gain
  (3.7) had no test. All ten have one now; a second pass of 30 changes (those
  ten, the alignment window, the Comparator tab, malformed lines) missed
  none.

---

## 3.8.1 — 2026-10-29 — a review of 3.8.0 (ChatGPT): provenance and alignment

ChatGPT reviewed 3.8.0 and corrected three things; all three are real and are
kept. Its notes (`LISEZ_MOI_OPTIMISATION_AUDIO.md` and a patch) are folded in
here rather than shipped as files.

### Corrected

- **An alternative preset named the wrong clone.** Under `--eq-weighting
  a+blend`, the *Files* section of the `blend` preset pointed to the main
  clone. It now points to its own WAV (a mistake of 3.8.0).
- **The final acoustic table used the whole reference.** The fit works on a
  stretch of the reference (`--reference-interval`, or the part transcribed
  by `--auto-text`), but the table reloaded the entire file, so levels and
  spectral proportions compared the clone with other words and pauses. It is
  now computed on the fitted stretch, and the table says which: `reference
  interval 0.00-14.98 s`.
- **The transcribed text could end on half a French word.** Whisper can
  split `s'adapter` into `s` and `'adapter`, and the character limit could
  then keep `pour s` with the audio of the whole word missing. An elision is
  now one unit, across segment and token boundaries; when the completed word
  does not fit, the prefix goes too, together with its audio interval, so the
  text and the interval stay paired. Other languages' apostrophes are left
  alone. This does not make the end of every transcript a grammatical end of
  sentence.

### Wording in the preset files

- *Audio search* now says that its criterion is ECAPA identity only (the
  `{}` objective applies to XTTS generation) and that the adoption bar is a
  heuristic threshold, not a statistical confidence interval.
- The hold-out WAVs are labelled *raw XTTS, before the []*.
- The curation length reads *keep target 45 s*: it is what was asked for, not
  necessarily what a shorter recording gave.

### Not changed

The `[]` search is still guided by ECAPA identity alone, which is why every
candidate is rejected on voices where post-processing barely moves it. A
return to zero does not show that zero is the best setting by ear. Changing
the criterion needs several texts, real renders and a check of intelligibility,
timbre and artefacts; making the values non-zero would prove nothing.

### Tests

- 12 new tests (346 in all): ChatGPT's six (the blend preset's WAV, the table
  on the fitted stretch, four elision cases) and six added here (a spaced
  elision inside one timed unit, an elision opening the excerpt keeps its
  prefix's start time, other languages' apostrophes, and three on the
  wordings above: the search criterion and its threshold, the raw hold-out
  renders, the curation target).
- Checked by putting each change back: 14 of ChatGPT's modifications, 13
  fail a test. The 14th (`first` recomputed after a merge) gives the same
  value either way, since the merged start equals the prefix's.

---

## 3.8.0 — 2026-10-29 — a voice preset says how it was made

Asked for: the preset files hold more than `{}` and `[]` — comments such as
the voice's name, and other information.

### What a preset now holds

- **Header** (as before): name, source and date, reference, clone
  references, one-line voice description, scores, note.
- **The two blocks**, directly under the header.
- **Commentary below them**, one `# ---- Title ----` section each:
  - *In words*: the `{}` and `[]` blocks translated field by field. A field a
    block leaves out reads *not set*, a historical `0` placeholder reads
    *inherited (0)*, and `hp`, `lp`, `NR`, `comp`, `de-ess`, `reverb` and
    `noise_gate` at 0 read *off*. This section is added to every preset,
    whoever saves it.
  - Pipeline presets: *Run* (seeds, budgets, objective and weights, number of
    XTTS generations, stages cut short), *Curation*, *Starting point* (the
    analyser's priors), *Conditioning* (references cloned from, confirmation
    verdict), *Tone fit* (EQ weighting, fitted sentence, stretch of the
    reference, target level), *Audio search* (off, adopted, rejected, failed
    or report unreadable, with the report's path), *Unseen sentences* (scores
    and text of each, alerts) and *Files*. An alternative EQ-weighting preset
    gets its own *Tone fit* and *Audio search*.
  - Comparator presets: *Tone fit*, *Audio search*, *Files*.
  - Analyser presets: *Analysis* (F0, variation, level, SNR, crest factor,
    voiced ratio, sibilance, breathiness).
- `voice_presets.save(..., info={title: lines})` takes the sections;
  `read_file` returns them as `info`; `info_text(name)` gives the commentary
  as text and `insert_text(entry)` the `# name - voice` line plus the blocks.

### Safety

- The generator ignores `#` lines, so a preset pasted whole still gives
  exactly two blocks (tested).
- Every value written into a comment is flattened to one line. A note, a
  reference path or a name holding a line break used to be able to leave the
  comment and add a `{...}` line of its own.
- A section titled like a header key (`Voice`, `Source`...) does not replace
  the header's value on reading.
- Building the commentary is wrapped: if it fails, the pipeline says so and
  saves the blocks anyway.

### `[Gen]`

- *Insert* and *Browse* add `# name - voice` above the two blocks.
- New *Info* button: the whole commentary of the selected preset.

### Tests

- 32 new tests (334 in all): the blocks in words, the layout, reading back,
  old files, line-break injection, the pipeline end to end with its tools
  replaced (every section, the audio-search outcomes, alternatives with their
  own report, a reused curated file, a failing commentary), the comparator's
  and the analyser's sections. The comparator's failed-search test also
  checks that the file does not read like a searched result.
- Checked by putting 23 bugs back one at a time (unsanitised values, sections
  not read or not closed, an unwritten or dropped section, an alternative
  sharing the main preset's report, a failure that aborts the save, a missing
  report passed off as fine...): every one makes at least one test fail.
- Not covered: the two `[Gen]` buttons, which need Tkinter; they only call
  `insert_text` and `info_text`, which are.

### Upgrading to 3.8.0

Nothing to do: files written before keep opening, and the next save of a voice
writes the new layout.

---

## 3.7.5 — 2026-10-28 — a small reverb renders

Prompted by the audio-search report of a real run (Vivienne, every field
searched): 5 of its 240 trials failed, all with `reverb` between 0.002 and
0.02 and the same FFmpeg error, exit status 234.

- `apply_reverb` builds `aecho=0.8:<out>:25|50|80:<d1>|<d2>|<d3>` with the
  decays 0.45, 0.30 and 0.18 times `wet`, rounded to two decimals, and
  `aecho` accepts decays in (0, 1] only ("decay[2]: 0.000000 is out of
  allowed range"). Any `wet` below 0.028 rounded one of them to 0: the effect
  failed, the generator printed "Reverb error" and rendered the voice dry. The
  search counted these trials as failed, as it should; a `[]` written by hand
  with such a value lost its reverb in the meditation.
- The decays now stop at 0.01, an echo 40 dB down. From 0.028 on, the filter
  string is the one rendered before, so existing blocks sound the same.

### Tests

- 2 new tests (302 in all): small reverbs render through the real FFmpeg
  without an error; the filter is unchanged from 0.028 on. Both fail without
  the fix.

---

## 3.7.4 — 2026-10-28 — a review of 3.7.3 (ChatGPT): one adoption bar, budgets checked first

ChatGPT's corrige6 was computed against 3.7.3 and applies to it without a
conflict; its code is taken unchanged, as the first commit of this version.
It changes four files; every other one is 3.7.3's, byte for byte, and the 19
checks of 3.7.3 still fail when their bug is put back.

### From ChatGPT's corrige6

- **One adoption bar.** A searched block needs a mean gain on the two other
  sentences above both 0.02 and twice the measured tolerance, with or without
  `--screen-audio`. In 3.7.3 the diagnostic changed the decision: with it the
  bar was twice the screening's tolerance, down to 0.008; without it, 0.02
  whatever the tolerance. The JSON records the rule.
- **Budgets checked before anything runs.** The pipeline checks at its start
  the budget a search needs with the fields it may change: 68 evaluations at
  most with every field and no target level, 64 with one. With
  `--search-all-fields` and a budget of 64 to 67, 3.7.3 found out at the tone
  fit, after the curation, the analysis and the optimiser, and stopped.
- `worst_case_budget()` probes the EQ at half its limit (beyond the limit when
  rounding to the exported precision would put that on the grid). At an EQ
  limit of exactly 0.5 dB, 3.7.3's probe sat on the grid and the bound came out
  3 evaluations short (65 for 68).
- **Include speed, pan and limiter** in [Auto] and [Cmp] passes
  `--search-all-fields`; ticking it selects `nelder` when the search was off.
  Both tabs check the budget the same way.
- A split-half identity score that is not finite is refused instead of
  falling back on the floor (`max(0.004, nan)` gives 0.004); the search then
  fails and the tone fit is kept. The docstring now says the halves differ by
  their words too: the tolerance is a heuristic, not a confidence interval.

### Added here

- Two tests corrige6 did not have: the [Auto] tab refusing a full search's
  budget of 64 without a target level (and taking it with one), and a block
  fitted with the default limit, then searched with a tiny one, whose EQ
  values are off the grid.
- README for the box, the adoption bar and the budget check. The two French
  delivery notes of corrige6 are folded into this entry, as in 3.7.3.

### Tests

- 300 tests: 3.7.3's 288, corrige6's 10, the 2 above. corrige6's changes were
  checked by putting each bug back, 14 cases: 13 make at least one test fail,
  two of them only with the tests added here; the fourteenth changes nothing
  the code can reach (the EQ probe at 0.5 dB, which the rounding fallback
  covers).

### Upgrading to 3.7.4

Install `audio_parameter_search.py`, `voice_comparator.py`, `xtts_pipeline.py`
and `xtts_studio.py` together, with the test files. A searched block is now
held to a bar at least as high as before, higher when the clip's two halves
disagree: compare searches of 3.7.4 with each other.

---

## 3.7.3 — 2026-10-27 — the search of every `[]` field (ChatGPT), pruned and held

ChatGPT's corrige5 was computed against 3.7.2 and applies to it without a
conflict: it is the first commit of this version, unchanged. The second one
changes what is listed under "Changed here".

### From ChatGPT's corrige5

- `audio_parameter_search.py` (new) maps each `[]` field to a [0, 1]
  coordinate. hp, lp and the gate are off below 0.2 and active above it, the
  limiter is on or off: a simplex can no longer turn `lp 0` into a 6 kHz
  low-pass by clipping it into a range. Every free field is tried on its own,
  both states of every switch included; the one-factor winners are combined,
  then refined with Nelder-Mead, or differential evolution and Nelder-Mead,
  within a strict budget. A failed trial is recorded and never selected; a
  baseline that cannot be scored stops the search.
- Comparator, `--optimise-audio`: two selection sentences instead of one; the
  candidate needs a gain on each, and a mean gain above 40 % of the fitting
  gain and above 0.02 (twice the tolerance after `--screen-audio`). Their
  renders are kept with `*_audio_search.json`. With `--target-dbfs`, each trial is
  rendered, its RMS measured over both channels and `vol` corrected until it
  is within 0.35 dB (holding `vol` did not hold the level once compression,
  NR, reverb or the gate changed it). An effect error printed by the generator
  fails the trial. The screening uses the same trial values. The dynamics fit
  says it keeps the block's value where it printed "-> 0" while keeping it, a
  bug of 3.7.2.
- Pipeline and tabs: method and budget reach every EQ fit; [Cmp] gets the
  search, its budget and a target level.

### Changed here

- **Pruning.** The block is adopted or rejected as a whole, so a field that
  does nothing for the score kept whatever value the optimiser left it at and
  rode along with the fields that do. After the search, each changed field
  goes back to its starting value when the block without its change still
  scores within the tolerance of the best found (the heuristic tolerance of
  the comparator: half the identity spread between the two halves of the
  render, 0.004 at least). The floor is fixed, so the total loss is one
  tolerance, not one per field; the fields whose one-factor trials moved the
  score least are tried first. One evaluation per field is reserved for it
  within the budget, so the minimum budget grows by that many (55 instead of
  41 for a block of all 14 fields; the default search needs 54 at most, under
  the tabs' 64).
- **Speed, pan and limiter are held** unless `--search-all-fields` (comparator
  and pipeline). The speed is the meditation's pace, which the Analyser derives
  from the measured syllable rate and a target pace; corrige5 searched it from
  0.75 to 1.25 against a score that does not measure pace. ECAPA averages the
  two channels, so pan is only a gain to it. The limiter protects against
  clipping. The screening still sweeps all three: it is a diagnostic.
- **Off by default** in the pipeline, [Auto] and [Cmp] (corrige5 turned it
  on). Measured here on 8 s of voice through the generator's chain, one render
  takes 1.25 s (EQ, comp, de-ess, limiter) to 1.6 s (with NR and reverb) on two
  cores, two renders per trial when a target level must be corrected; 400
  trials per EQ fit, two fits per voice with `a+blend`.
- **A failed search keeps the tone fit.** corrige5 exited with status 1, which
  stopped the whole pipeline at that voice; a failure after an adoption could
  leave the half-adopted block. Now the block is the tone fit, exactly as
  without the search, the run succeeds (and saves its preset), and the
  pipeline's recap lists each failed search with its report.
- `EQ error` and `Limiter error`, the generator's own wording when FFmpeg fails
  there and returns the audio unprocessed, now fail a trial too.
- The two French delivery notes of corrige5 (`AMELIORATIONS_XTTS.md`,
  `LISEZ_MOI_OPTIMISATION_AUDIO.md`) are folded into this entry: they
  described its defaults.

### Measured

A simulated ECAPA where only `eq_mid` matters (+0.036 from −4 to −1 dB), every
other field moving the score by render noise only (σ = 3·10⁻⁴), on a
tone-fitted block with speed 0.9; the search and the adoption rule are the
real ones, 20 draws, `vol` held by a target level:

| | corrige5 | 3.7.3 |
|---|---|---|
| Blocks adopted | 20 / 20 | 20 / 20 |
| Fields changed | 13 free fields; speed, pan, reverb, NR every time | `eq_mid` only |
| Final speed (start 0.9) | 0.76 to 1.23 | 0.9 |
| Largest pan | 0.96 | 0 |
| Final `eq_mid` (best −1) | −1.12 to −0.76 | −1.14 to −0.81 |

With a hypothetical penalty for the Rubber Band stretch added, corrige5 set
the speed to 1.0 in the 20 draws.

### Tests

- 15 new tests (288 in all): the inert fields that rode along with a real
  gain, now pruned; the total loss of one tolerance; pruning within the strict
  budget; held fields kept in every render, freed on request; the budget floor
  covering the default search; a failed search, before and after an adoption,
  keeping the tone fit with a successful run and its preset; the pipeline going
  on, with the failures in its recap; the EQ and limiter errors; the defaults;
  a hold-out that regresses rejects even with a good mean; the dynamics fit's
  message. corrige5's tests follow the new defaults and minimum budget.
- The changes of this version were checked by putting the old behaviour back
  (19 cases), and corrige5's additions the same way (12 cases): each makes at
  least one test fail, except two of corrige5's that change nothing the code
  can reach (two hold-outs are always rendered; the optimisers stop on their
  own counts before the budget guard).

### Upgrading to 3.7.3

Install `audio_parameter_search.py`, `voice_comparator.py`, `xtts_pipeline.py`
and `xtts_studio.py` together, with the test files. The audio search is off:
choose `nelder` under **Audio search** in [Auto] or [Cmp], or pass
`--optimise-audio nelder`, and listen to the two validation renders
(`*_audio_holdout1_base.wav` / `_candidate.wav`) before keeping a searched
block.

---

## 3.7.2 — 2026-10-26 — the Comparator compares smoothed spectra; a review of 3.7.1 merged

Prompted by a pipeline run on a 16 kHz reference. The tone fit moved the shape
error from 5.71 to 5.70 dB and raised `eq_low` by 1.9 dB, while its own final
table showed the clone with 67.7 % of its energy below 300 Hz against 52.7 %
for the reference, and 30.2 % against 45.4 % from 300 Hz to 3 kHz.

### Comparator: spectra compared over bands

- Below about 1 kHz the long-term spectrum of a voice is a comb: peaks at the
  harmonics of F0, hollows between them, almost nothing below F0. Where the
  teeth fall depends on the melody of the sentence, which a clone never
  repeats. Compared point by point on 256 log-spaced frequencies, more than
  half of them below 1 kHz, the teeth made the error: on a synthetic 204 Hz
  voice, 4.7 dB whether the clone had the reference's fundamental or 4 dB too
  much of it. No EQ can follow the teeth, and the least squares in dB, pulled
  by the hollows, boosted `eq_low`.
- `ltas_match.grid_db` reads the mean power of a band around each frequency,
  max(250 Hz, a third of an octave) wide: 250 Hz spans one harmonic spacing up
  to that F0, and the third octave takes over above 1.1 kHz, where the
  harmonics merge. `compute_ltas` uses it (`floor_hz=0` reads point by point).
  On the voice above: 0.27 dB for the same voice, 1.31 dB with the stronger
  fundamental.
- `ltas_match.fit_eq_psd` fits the EQ on the render's own power spectrum: the
  gains it was rendered with are taken out bin by bin, the candidate gains and
  any filter change put in, and the result is smoothed like the measurement.
  Every linear stage is exact this way; through the generator's own chain the
  predicted error held to 0.02 dB.
- The gains are fitted as they are exported, within `--eq-limit`. 3.7.1
  fitted a step per band and clipped the sum, so a band at its bound left the
  others fitted for a move it could not make (on a test case, 0.32 dB of error
  where the bounded fit leaves 0.22).

Synthetic harmonic voices, 8 s, a 16 kHz reference, through the generator's own
chain from `hp` 95 and `lp` 9000; share of the energy below 300 Hz:

| Clone | Reference | Start | 3.7.1 | 3.7.2 |
|---|---|---|---|---|
| Same voice, other intonation | 27.2 % | 24.9 % | 42.1 % (EQ +4.0/−2.5/−3.1) | 27.2 % (+1.4/−0.1/−0.1) |
| Fundamental 4 dB too strong | 27.2 % | 45.4 % | 53.4 % (+0.9/−1.6/−2.3) | 31.9 % (−4.0/+0.3/+0.1) |

`eq_low` is a bell at 120 Hz: at its −4 dB bound it reaches a 204 Hz
fundamental only in part.

### From a review of 3.7.1 (ChatGPT)

Taken:

- [Cmp] tab: 3 passes by default (1 before; the script and the pipeline run
  3, and a filter change needs pass 2), and the threshold named for what it is,
  "Stop if EQ/volume change <" (it said "score delta").
- A C6 confirmation cut by the budget before one complete comparison keeps the
  base, and the log names the screening winner it does not adopt. 3.7 kept
  that winner, unconfirmed; a winner of single draws is too often a lucky one
  (in 3.6.1, 22 % of the runs on pure noise changed a setting).
- French numbers in the WER: `pron_score` matches a number Whisper writes in
  digits with the French cardinal of the text, both ways (« 48 » and
  « quarante-huit », « vingt et un », « quatre-vingts », « deux cent un »,
  hyphenated or not). A different number, a missing one or an added word still
  counts; dates, decimals, signed numbers, ordinals and leading zeros are left
  alone. Results keep the raw WER (`wer_raw`), and the hold-out report shows
  both when they differ. On the real log, the sentence « Quarante-huit
  personnes … numéro trois » goes from 4 errors in 9 words to 2: the
  « c'est toi » Whisper heard at the end.
- The result JSON records `score_definition` (objective, weights, WER
  normalisation).
- The Comparator no longer calls the identity of one unseen sentence "what
  your generated meditation will resemble".

Redone:

- Language. The review stopped any run whose command and `[]` disagreed, but
  `parse_audio_block` fills in FR for a block that names no language, and the
  Validator falls back to FR when the command names none: an English command
  with a `[]` without a language, or a Validator run without one on a
  `[1, EN, …]` block, were refused for a mismatch nobody asked for. Now only
  two named languages can disagree; otherwise the one named wins, FR when
  neither is. A `[]` without a language no longer imposes FR on an English
  command, which 3.7.1 rendered and scored in French.
- Timbre. The review stopped the whole search when one take's timbre could not
  be measured, which is what a failed render (no usable voiced audio) gives: in
  a simulation, the search stopped at its third render. Such a take now counts
  with the worst timbre, 0, in the same formula as the others (3.7.1 used its
  identity alone, on another scale), and the log says so. When most takes fail,
  from the third on, it is the reference or the tools, and the search stops
  with that message.

### Tests

- 29 tests: the bands and the PSD fit (a known bell found exactly, a band kept
  at its bound and the others fitted knowing it); harmonic voices (point by
  point the comb hides a real difference, another intonation is no tone to
  correct, a too strong fundamental is cut with its prediction within
  0.02 dB); the review's 13 number tests and 2 language tests, and 3 more on
  the language (only two named languages can disagree, the Comparator keeps an
  asked EN, the Validator takes the block's EN); a failed take scored with the
  worst timbre, a systematic failure that stops; the result's score
  definition; the tab and the message. 259 tests in all.
- Each change was checked by putting its bug back (17 cases): every one makes
  at least one test fail. The checks of 3.7.1 still hold, 19 of 21; the other
  two were on code 3.7.2 replaces.

### Upgrading to 3.7.2

Install `ltas_match.py`, `voice_comparator.py`, `voice_validator.py`,
`pron_score.py`, `xtts_optimize.py` and `xtts_studio.py` together, with the test
files. Tone fits and their shape errors change: compare the errors of 3.7.2
runs with each other, not with older ones. French scores of sentences with
numbers change too: run a search again to rank its candidates with the new
WER.

---

## 3.7.1 — 2026-10-26 — the low-pass is a treble tilt; the Comparator can switch it off

Prompted by a Comparator `[]` that no longer moved. In four fits of one voice,
the first pass was kept, the second rejected by 0.03 to 0.05 dB, and `eq_high`
ended at its +4 dB bound, the clone still short of treble (5–8 kHz sibilance
−17.1 dB against −14.4 dB for the reference).

The cause is the low-pass. The generator applies pydub's first-order RC
filter, and at the 24 kHz of an XTTS render it is a tilt of the whole upper
band, not a cut above `lp` (dB, within 0.01 dB of pydub measured through a
render):

| `lp` | 4 kHz | 6 kHz | 8 kHz | 11.9 kHz |
|---|---|---|---|---|
| 7000 | −2.7 | −4.3 | −5.5 | −6.4 |
| 9000 | −2.1 | −3.4 | −4.5 | −5.3 |
| 12000 | −1.5 | −2.6 | −3.5 | −4.3 |
| 16000 | −1.1 | −2.0 | −2.8 | −3.4 |

The Analyser wrote 7000 to 9000 Hz by voice type, as a "hiss guard". The
Comparator, finding the clone short of highs, opened it by 1000 Hz (lp 10000
still takes 4.1 dB at 8 kHz) and fitted the EQ as if the filter had not moved,
so `eq_high` spent its range giving back what the filter took. Nothing in the
fit modelled the filters: `ltas_match` had analogue one-pole formulas, unused,
which put lp 9000 at −2.5 dB at 8 kHz.

### Comparator

- `ltas_match.rc_lowpass_db` and `rc_highpass_db` are pydub's exact
  recursions at the render rate; `filter_change_db` gives what a change of
  `hp`/`lp` does to a spectrum.
- Pass 1 weighs up to three filter settings: what `derive_hp_lp` proposes,
  the low-pass off (whenever one is on), and the block's own. For each, the
  EQ is fitted on the curve those filters will give, and the shape error it
  leaves is predicted. The low-pass off is rendered first when its prediction
  is better, the block's own filters last, and the first render that improves
  the measured error is kept. A filter change the render does not show is not
  kept, like any other change.
- `derive_hp_lp` switches the low-pass off when the clone lacks highs, instead
  of opening it by 1000 Hz; a clone with too much treble still gets a lower
  one. Its rule alone (more than 3 dB missing above 6 kHz) misses a block
  pasted back with `eq_high` +4, where the bell hides part of the filter's cut
  (−2.9 dB there). The prediction does not miss it.
- A filter change in pass 1 earns pass 2, even when the EQ hardly moved.
- Each pass prints its predicted error and the filter change:
  `pass 1: rendered shape error 1.38 -> 0.68 dB (predicted 0.68); EQ=(+1.1/-0.4/-0.2), volume=+0.0 dB; low-pass 9000 Hz -> off; kept`
- `--optimise-audio` holds a filter that is off (clipped into 6000–16000 Hz,
  lp 0 started the search at a 6 kHz low-pass), and `vol` under
  `--target-dbfs` (the search traded the target level for ECAPA cosine). It
  prints what it holds.
- `--screen-audio` tries the low-pass off. `--fit-identity` tries
  "low-pass off", when one is on, instead of lp 16000 (−2.8 dB at 8 kHz).
- `--fit-identity` with `--no-fit-dynamics` stopped on a NameError after the
  identity search.

### Analyser

- `lp` is 0 (off) for every voice type, instead of 7000 to 9000 Hz. `hp` is
  unchanged.

### Generator

- Values unchanged, so existing presets and scripts sound the same. The
  comments said "cut everything above 8 kHz"; they now say what the filters do.

### Measured

Voice-like noise (a speech spectrum, syllabic modulation, 6 s, `hp` 90)
through the generator's own chain (pydub filters, FFmpeg EQ, limiter); the
reference is another draw of the same spectrum at 44.1 kHz. Weighted shape
error, dB, 80 Hz to 8 kHz; 0.68 is about what the two draws differ by.

| Clone, filters | Start | 3.7 | 3.7.1 |
|---|---|---|---|
| Same timbre, lp 9000 | 1.38 | 0.96 (lp 10000, `eq_high` +1.9) | 0.68 (lp off, −0.2) |
| 3 dB short of treble (2.5 to 7 kHz), lp 9000 | 2.29 | 1.40 (lp 10000, +3.8) | 0.89 (lp off, +1.6) |
| Pasted back: `eq_high` +4, lp 9000 | 1.13 | 1.00 (lp 9000, +2.0) | 0.68 (lp off, 0.0) |
| 4 dB too bright (3 to 7 kHz), lp 9000 | 0.80 | 0.78 (lp 9000) | 0.78 (lp 9000) |
| 4 dB too bright, lp off | 1.51 | 0.78 (lp 10000) | 0.78 (lp 10000) |
| Same timbre, lp off | 0.76 | 0.68 | 0.68 |

The predicted errors matched the rendered ones to 0.01 dB. The check covers
80 Hz to 8 kHz, like the whole fit: what switching lp 9000 off adds above
8 kHz (5 dB at 10 to 12 kHz) is not measured, so listen to the top end.

### Tests

- The filter models against pydub through a real render (5 settings, within
  0.05 dB), `filter_change_db`, and `derive_hp_lp` switching off rather than
  opening.
- The tone fit through an exact model of the chain: a low-pass that only dulls
  the clone is switched off with a flat `eq_high`; a pasted-back block lets its
  boost go, although `derive_hp_lp` alone keeps the filter; a render worse than
  predicted falls back to the block's filters; a change the render does not
  show is not kept; a bright clone keeps its low-pass and the low-pass off is
  not even rendered; a filter change earns pass 2. Then once through the
  generator's own chain.
- `identity_axes`, and `main()` with a stub encoder: the optimiser holds an
  off low-pass and a target level, the screening and the identity search try
  the low-pass off. The Analyser on four synthetic voices (skipped without
  librosa). 230 tests in all.
- Each change was checked by putting its bug back (21 cases): every one makes
  at least one test fail.

### Upgrading to 3.7.1

Install `ltas_match.py` and `voice_comparator.py` together (the Comparator
uses the new models), with `voice_analyser.py`, the generator and the test
files. A preset keeps its `lp`; the Comparator proposes switching it off on its
next run, if the fit is better without it. A short `[]` that stops before `lp`
still takes the voice's previous `[]` or, without one, the generator's default,
8000: write `0` there to switch it off.

---

## 3.7 — 2026-10-26 — the conditioning search decides on fresh seeds

Prompted by two real pipeline logs of one voice: a 45 s reference with three
GPT lengths and three reference caps, then a 52 s one with four of each. The
conditioning search judged every candidate on one render, with a draw-to-draw
spread of 0.026 to 0.033 per render: a lone challenger needed +0.061 to +0.076
to be adopted, and the joint grid of C5 grew to 87 candidates (bar 0.146), so
nothing was ever adopted. On the second run, three of the four best draws of
C5 (0.751, 0.730, 0.729 against 0.635 for the base) came from one GPT pair,
gcl 20 s with chunk 8, under three reference caps: the same GPT conditioning
three times, so very likely the same tokens — one draw of evidence, which no
stage could check.

### C6 — confirmation on fresh seeds

- C0 to C5 still screen one render per candidate, and what they adopt still
  steers the next stages, but no longer decides the result. C6 renders the
  stages' winner and the best other screened candidates (3 in all,
  `CONFIRM_FINALISTS`) on the noise probe's 4 seeds and compares each with the
  base on those same seeds, mean against mean. The base's renders there are the
  probe's own, so they cost nothing. The best mean replaces the base only if it
  beats it by more than `t(1 − α/F, df) · sd · √(2/4)`: one-sided Student t
  for the pooled spread of every render of the comparison, Bonferroni over the
  `F` candidates, `α` = `--adopt-alpha`. Otherwise the base stays, and a
  screening winner that fresh seeds do not confirm is named.
- Fresh seeds matter: the best of twenty single draws is mostly the luckiest
  (winner's curse), and the screening draws that chose the candidates are not
  part of their means. A candidate whose renders are identical to an earlier
  one's (`= same audio as`) is that one again and is not confirmed twice.
- A budget too small for one complete comparison leaves the screening's
  winner, unconfirmed, and says so; `--adopt-alpha 1` (the old "any gain
  wins") skips C6.
- The t quantile comes from the Cornish-Fisher expansion (no scipy): within
  0.2 % of the exact value from 6 degrees of freedom (C6 has 6 to 12 on 4
  seeds), within 1 % from 4.

### C5 — capped, GPT changes first

- C5 renders at most 8 new combinations (`C5_SCREEN`), nearest first, and
  never the renders C6 needs: below the plan, C5 is cut first. Combinations an
  earlier stage rendered cost nothing and count as screened.
- At the same distance, a change of the GPT settings goes before a change of
  the reference cap. With one reference and no normalisation, a cap at or above
  `gpt_cond_len` leaves the GPT conditioning (its first `gpt_cond_len` seconds,
  which decide the tokens) as it is: XTTS uses the cap for the speaker
  embedding only. With 8 renders, the grid of the second run reaches the gcl
  20 s / chunk 8 pair this way, and not in plain distance order.

### Budgets

- The noise probe renders the base with 4 extra seeds (3 before), the seeds C6
  reuses.
- Plans: 34 for the pipeline's default fields (21 before), 46 for the fields of
  the first run (53), 48 for the second (93). `--cond-budget` defaults to 34 in
  `xtts_optimize.py`, `xtts_pipeline.py` and both GUI tabs (24 before).

### Measured on simulations

Scores simulated with a known true effect per setting and a random spread per
render; the search itself runs unchanged.

| Configuration, spread | Real gain | 3.6.1 found | 3.7 found |
|---|---|---|---|
| Second run (52 s, 4 GPT lengths, 4 caps), 0.03 | +0.04 on chunk 8 | 33 % | 47 % |
| same | +0.06 on chunk 8 | 52 % | 82 % |
| same | +0.06 on gcl 20 / chunk 8 only | 20 % | 51 % |
| same | none: another GPT setting chosen | 33 % | 2.5 % |
| Pipeline defaults, 0.018 | none: any conditioning change | 45 / 200 | 9 / 200 |

Renders per run on the second run's configuration: 89 in 3.6.1, 41 in 3.7. A
gain of +0.02 for a spread of 0.03 is found in 4 to 11 % of the runs: that
small, it is out of reach of 4 seeds, and keeping the base is the honest
result.

### Result and recap

- Result JSON: `conditioning_confirmation` (seeds, base and its mean, screening
  winner, each candidate's screening draw and mean, bar, sd, degrees of
  freedom, verdict). The conditioning winner block prints the confirmed mean.
- The pipeline recap prints C6's verdict, and the screening winner it did not
  confirm.

### Tests

- `test_confirmation_regressions.py`, 23 tests: the decision (bar, Bonferroni,
  pooled sd, floor, `α` = 1) and the t quantile against scipy; then runs where
  each setting has a known true effect — a real gain one draw cannot show is
  adopted, a lucky draw of the same size is not, a single-draw adoption that
  fresh seeds do not confirm goes back to the base, a real one is confirmed,
  the probe renders are reused, identical audio is confirmed once, C5 leaves
  C6 its renders, a cut confirmation says so and reverts nothing, and the
  structure of the second run reaches gcl 20 / chunk 8.
- The plan tests run the noise-aware rule too (it is the one that fills C6),
  and the joint-search tests keep their purpose within C5's cap; one more test
  shows the cap's price, a pure three-way interaction left unscreened. 213
  tests in all.
- Each change was checked by putting its bug back (28 cases): every one makes
  at least one test fail.

### Upgrading to 3.7

Install `xtts_optimize.py`, `search_plan.py`, `xtts_pipeline.py` and
`xtts_studio.py` together (the plan arithmetic is shared), with the test
files. A command with an older `--cond-budget` keeps working: 93 is more than
the new plan and is not all spent; 24 or 21 is less, the header says so, and
C5 is cut first, then C6. In the [Auto] tab, **auto** (or **auto all**) sets
the plan of the fields on screen.

---

## 3.6.1 — 2026-10-25 — the Validator renders what the script renders; `{}` per voice

Prompted by a listening test: the same sentence ("Salut Stéphane. c'est
élodie") made a liaison with seed 42 and not with seed 80. Changing the seed of
one sentence is the fix, and it needs the Validator to reproduce the script.

### Validator

- The text goes through the Generator's own `clean_text()` before XTTS: the
  final punctuation and the pitch marks are removed, as in the script. The raw
  text was rendered, so the same sentence, `{}` and seed gave a different take
  in the Validator and in the script, and a seed chosen in the Validator did not
  reproduce. The console prints the text as the generator renders it when it
  differs, and the accent score compares Whisper with that text.
- With a generator older than this Validator (no `clean_text`), the text is
  rendered as typed and the console says so.

### Generator: `{}` blocks

- A short `{}` block takes the fields it leaves out from the voice it names. It
  took them from the voice in use: with two voices, `{2, 17}` met while voice 1
  spoke gave voice 2 the settings of voice 1 with seed 17. One voice was not
  affected.
- Inside `[parallel]`, the `{}` written before each `[N, ...]` — the
  documented layout — were discarded: the `[]` reloaded the settings from
  outside the block. They now apply to their voice's text, stay local to the
  block as before, and a short one inherits from the last `{}` of its voice in
  the block.

### Tests

- 7 new tests (189 in all): the Validator's text with the real `clean_text`,
  pitch marks, an older generator; short blocks per voice and from the globals;
  the script loop's use of the helper; a parallel block in the documented
  layout, with a short block and nothing leaking out.
- Each change was checked by putting its bug back (8 cases): every one makes at
  least one test fail.

### Upgrading to 3.6.1

Install `voice_validator.py` and `guided_meditation_generator_v23.py` together
(the Validator reads `clean_text` from the generator), with the new test file.

---

## 3.6 — 2026-10-24 — timbre on voiced frames, readable hold-out, EQ headroom

Prompted by a real pipeline log (one voice, Resemblance priority, 9 seeds).
Nothing was adopted, and decomposed over the 9 seeds of S1 the timbre term
carried 86 % of the score's draw-to-draw noise (sd 0.058, against 0.015 for
ECAPA and 0.021 for the accent). The mean accent on the two unseen sentences
fell from 0.946 to 0.495 while the report said "no large score drop", and the
renders had been deleted. The loudest peaks of the fitted clone were clamped,
then lowered to −2.1 dBFS.

### Timbre term of the objective (`both`, `timbre`)

- Pitch, brightness and HNR are measured on the **voiced frames** only, each
  weighted by pyin's voicing probability. They were averaged over the whole
  file: a frame of silence weighed as much as a vowel in the centroid, and the
  "HNR" was the harmonic/percussive energy ratio of everything, consonants and
  pauses included (−1.3 dB on a reference that Praat puts at 15.7 dB).
- Pitch: level-weighted mean in semitones, tracking errors more than 7 st from
  the centre left out (the plain median varied by as much as 0.66 st, sd, on
  the same audio). Brightness: centroid of the voiced magnitude spectrum. HNR: Praat's
  (frames above 0 dB, median), as in the Analyser and the Comparator; without
  parselmouth, the harmonic/percussive ratio of the voiced frames, on another
  scale. The method is recorded, the clones are measured with the reference's,
  and two files measured differently are not compared.
- Measured on four real voices (`Voices_Cloning/`), with only the pauses and
  breaths around the same 4 s of speech changed: the distance moved by
  0.52–0.76 (sd) the old way, 0.06–0.10 now; a 4 dB EQ change on the highs
  still moves the centroid by about 70 Hz. In the optimiser's own terms, on a
  simulation where the seeds only move pauses and breaths around real speech:
  draw-to-draw noise 0.015 → 0.007, adoption bar 0.034 → 0.016, and a 4 dB
  brightness change went from 0.3 to 1.2 times the bar. Real XTTS renders also
  vary in prosody and voice quality, so the gain on a real run will be smaller;
  the noise line of the next run says by how much.
- Not fixed: the reference says other words than the search sentences, so each
  sentence keeps its own offset from it. It is the same for every candidate of
  a search; the Comparator, which fits on the matching stretch of the
  reference, stays the place where brightness is matched.
- Scores of `both` and `timbre` from 3.5 and 3.6 are not comparable.

### Hold-out report

- Each unseen sentence is reported: accent, identity, score, WER, the language
  Whisper heard, the text and the transcript.
- A sentence is flagged when Whisper heard another language or nothing, or
  when its accent is more than 0.2 below the search's (spelled-out numbers
  written as digits cost about 0.1). The closing line then says that the
  score drop alone does not show it, instead of "no large score drop", and
  tells how to tell a draw from the voice: the same sentence with two other
  seeds in the Validator.
- The "one sentence is carrying the mean" check compared the median with the
  mean, which are equal for two sentences: it now runs from three.
- `--holdout-wav-prefix` keeps the unseen renders (raw XTTS, as scored). The
  pipeline names them after the clone (`*_pipeline_clone_holdout1.wav`), lists
  them in the recap with the flagged sentences, and the result JSON carries
  `holdout_detail` and `holdout_alerts`.

### Identical renders

- A setting can leave the render bit-identical: in the log, rep_pen 4, 7 and
  10 and top_k 70 gave exactly the base render. Not a bug — the value reaches
  XTTS — but once repeated tokens fall outside the top_p nucleus, a stronger
  penalty changes nothing, and top_k changes nothing above the size of that
  nucleus. Such a render is now recognised: its line says
  `= same audio as [S  6]` and it is not scored again. It still counts in the
  budget; skipping it before generating would not be safe, since a stronger
  penalty can shift the nucleus by one token.

### EQ headroom in the render chain

- The EQ stage writes 16-bit audio, so a boost reaching full scale was limited
  there — before the volume step. On the real fit (eq_mid +3.3, eq_high +4,
  volume −2), the loudest peaks were clamped at −0.1 dBFS and came out at
  −2.1 dBFS. The EQ now lowers the audio by the sum of its boosts, in the same
  filter graph, and the volume step gives it back, in floating point, before
  the final limiter.
- Only when nothing after the EQ depends on the absolute level and the limiter
  is on: noise reduction, compression and the gate work on thresholds in dBFS,
  so with any of them on the chain is unchanged. The Comparator renders through
  the same chain, so its fit measures the corrected audio.

### [Auto] Pipeline

- **auto all** runs every auto in the order they depend on each other: Keep s,
  Max reference s, Reference lengths to test, gcl s, Chunk lengths,
  Conditioning budget, Budget. An empty Reference lengths stays empty. Pressed
  one by one in another order, the conditioning budget was computed before the
  fields it counts: 21 instead of 53 in the log.
- **Search sentences file** and **Unseen sentences file** pass
  `--probe-text-file` and `--holdout-text-file`; the first two lines of each
  are used. With a search file and no `--text`, the optimiser now searches on
  the file's sentences: the built-in default sentence used to come first, so a
  two-sentence search used a single line of the file.
- Before a run, a seed like `160180` among `0 42 … 200` is flagged as two seeds
  typed without a space. It still runs, as one seed.
- **Stop** is reported as `[STOP] Stopped.`: it kills the child (code −9),
  which was reported as `[ERR] Error (code -9)`. Same in the [Ana] tab, which
  also printed its stop message in French and "Analysis complete" after a stop.

### Analyser

- The meditation-pace line said that speed 0.8 gives 3.5 syllables/s for a
  7.5/s voice. The speed is clamped at 0.8, which gives 6.0/s: the line now
  says what the speed gives, what the target would need, and why it stops at
  0.8.

### Tests

- 32 new tests (182 in all): the voiced-frame timbre on synthetic voices
  (pauses, an unvoiced burst, brightness, octave errors, breathiness, silence,
  forced HNR method), the clones measured like the reference, the hold-out
  report and its kept renders end to end, the pipeline's prefix and recap,
  identical renders, the EQ headroom decision and its effect through the real
  FFmpeg chain, joined seeds, the pace message, custom search sentences, and
  the GUI's real `run_cmd` stopped and failing.
- Each change was checked by putting its bug back (20 cases): every one makes
  at least one test fail. The timbre tests need librosa, and parselmouth for
  the Praat case; they are skipped without.

### Upgrading to 3.6

Install the changed files together: `xtts_optimize.py`, `xtts_pipeline.py`
(it passes `--holdout-wav-prefix`, which an older optimiser rejects),
`guided_meditation_generator_v23.py`, `voice_analyser.py`, `xtts_studio.py`,
`search_plan.py`, and the four new test files.

---

## 3.5 — 2026-10-24 — priority, tone-fit A/B and production level

Asked for: auto buttons for EQ weighting, Optimise audio, Target dBFS, w_acc,
w_id, Objective and gcl s. Only gcl s can be computed from the audio; the
others are choices, so they got a menu, an A/B or a default instead, and
Optimise audio stays as it was (`none` is the only setting that does not tune
the audio block to please ECAPA).

### [Auto] Pipeline

- **Priority menu** for w_acc, w_id and Objective together: Resemblance
  (0.3 / 0.7, `both`), now the tab's default, or Balanced (0.6 / 0.4,
  `identity`, the earlier default). A field edited by hand shows Custom;
  typing a preset's values back finds it again.
- **gcl s** moved to the grid of conditioning lengths, with an auto button:
  the 20 / 30 / 45 / 60 ladder up to what XTTS reads of the shortest file,
  which is the last value (from 10 s for a file shorter than 20 s). No value
  is ignored by the search or reads the same audio twice. The 20 s floor is
  the one the tab already kept, after one Paris-French voice came out
  Canadian at 6 s.
- **Target dBFS −20** by default. Matching each reference gave the voices of
  one meditation different levels and drove a loud reference into the
  limiter. An empty field still matches.
- **EQ weighting `a+blend`**, the new default, renders two tone fits of each
  voice (below).

### Two tone fits of the same clone

- `xtts_pipeline.py --eq-weighting` takes several weightings (`a+blend`,
  `a,blend`): the first gives the preset, each further one another tone fit,
  written next to it (`*_pipeline_clone_blend.wav`) and stored as the preset
  `<name> blend`. The recap gives its `[]` as a comment, so a pasted recap
  still holds one `[]` per voice, and the command for a blind test with
  `listening_test.py`.
- The further fit works on the very same material: the first fit's untouched
  render and the same stretch of the reference, so only the weighting
  differs. The comparator gained `--raw-clone WAV` (fit on an existing
  render) and `--reference-interval BEGIN END` (the stretch to compare
  with), and prints its fit input (`[*] Fit input: {...}`) for a later run
  to reuse. On a reused clone it loads XTTS only if the unseen-text identity
  check or the audio optimisation needs it; the further fit needs neither.
- Why an A/B rather than a rule: in this fit the A-weighting is floored at a
  quarter of its 1 kHz weight, reached at about 180 Hz. A bass at 120 Hz and
  a low female voice at 170 Hz get the same weight on their fundamental, a
  voice at 220 Hz barely more (0.32): pitch does not decide between `a` and
  `blend`. The pipeline's help no longer says that `voice` is better on a
  deep voice.

### Tests

- 9 new tests: the Priority menu, the defaults reaching the pipeline, the
  gcl s auto and its ladder, the comparator refitting a given clone without
  XTTS on the given stretch, its argument checks, the pipeline's second fit
  (same raw clone, same text and stretch, commented recap, second preset
  without the first fit's unseen identity), a failed second fit keeping the
  first, and the weighting lists.
- Each addition was checked by putting a plausible bug back (12 more cases,
  30 in all): every one makes at least one test fail. All 150 tests pass.

### Upgrading to 3.5

Install the changed files together: `xtts_studio.py`, `xtts_pipeline.py`,
`voice_comparator.py` (the pipeline's second fit needs `--raw-clone`),
`search_plan.py`, and the three test files.

---

## 3.4 — 2026-10-24 — safe budgets in the [Auto] tab

Asked for: a button that sets a safe value next to the budget and
conditioning fields of the [Auto] Pipeline tab.

### Auto buttons ([Auto] Pipeline)

- **One source for the schedule.** `search_plan.py` (new) holds the search
  grids, the noise probe, the C2b reserve and the arithmetic of both plans.
  `xtts_optimize.py` takes its constants from there, so the search and its
  plan cannot drift apart, and the tab uses the same functions before any
  model loads.
- **Budget**: the whole sampling plan for the seeds on screen, beam/greedy
  probe included, in the longest case. The analysis decides the starting
  temperature, and off the S2 grid it costs 6 generations more than at 0.55
  or 0.65. 5 seeds: 60; 9 seeds: 68; 9 seeds with the beam/greedy probe: 80.
- **Conditioning budget**: an upper bound over every path the conditioning
  stages can take, whichever candidates win, plus the noise probe and the
  reserve C2b leaves for C3. Checked by running the optimiser under
  simulation with every gain adopted, so that the noise sends each run down
  a different path: no stage cut, C5 complete, never more generations than
  the plan. Defaults: 21 (19 used). With reference lengths `20 30 45`: 45
  (43 used).
- **Max reference s**: the whole number of seconds that reads all the audio
  XTTS gets: the curated file the run will make, an existing curated file it
  will reuse, or the reference itself without curation. The longest voice
  decides, at most 60 s. XTTS cuts every file to this length before the
  speaker embedding and the GPT conditioning alike (TTS 0.22.0,
  `get_conditioning_latents`).
- **Reference lengths to test**: the 20 / 30 / 45 / 60 ladder below the
  shortest of those files, plus the length that reads all of it.
- **Chunk lengths**: the 4 / 6 / 8 / 10 ladder up to the shortest usable
  gcl s, so every chunk pairs with every GPT length.
- **Keep s** auto only lowers the value. It used to set it to 80 % of the
  usable speech of the shortest reference, which raised it past 100 s on a
  long recording: curation then kept almost everything, and XTTS read only
  the first Max reference s of it.
- Before a run, the tab warns when a budget is below its plan. An empty
  field counts as the pipeline default in every computation, as it does in
  the run.

### Re-curate

- **Re-curate** checkbox, passing `--recurate`. Without it the pipeline
  reuses an existing `<ref>_curated.wav`, whatever Keep s says now; the
  voice readout now says so, with the file's length.

### Curation

- **The curated file is exactly Keep s long.** Segments are joined with a
  10 ms crossfade, and the selection stopped as soon as the segments added
  up to Keep s. Windows on a 2 s grid often add up exactly, so an even Keep s
  came out 10 ms per join short: 29.95 s for 30 with 6 segments. The
  analyser starts `gpt_cond_len` at the file's whole seconds, so the search
  started from 29 and tested it against 30, two near-identical settings, and
  a conditioning budget computed for 30 no longer covered the run. The
  selection now counts the crossfades. Files curated before 3.4 keep their
  length; the auto buttons read it.

### Optimiser

- The header prints the conditioning plan next to the sampling plan
  (`Conditioning plan: up to N generations for a budget of B`), with the
  `--cond-budget` that runs every stage in full.

### Documentation

- `max_ref_len` caps each file for the GPT conditioning too, not only for
  the speaker embedding; `--probe-texts` is not in the GUI; the 5 % of the
  adoption rule holds per stage and only if the noise were known exactly
  (see [Known limits](#known-limits)).

### Tests

- `test_budget_plan_regressions.py`: 14 new tests. The conditioning plan
  against the real optimiser run down many paths; the sampling budgets
  60 / 68 / 80 against the optimiser's own header; the assumptions the plans
  take from the analyser and the pipeline; the [Auto] tab's buttons,
  Re-curate, empty fields and the pre-run warnings, with stand-in widgets;
  the curated file's length. The tab was also driven for real, Tk under a
  virtual display.
- Each fix was checked by putting its bug back (18 cases): every one makes
  at least one test fail. All 141 tests pass with Python 3.11.

### Upgrading to 3.4

Install the changed files together: `search_plan.py` (new),
`xtts_optimize.py` and `xtts_studio.py` (both import it),
`curate_reference.py` and `test_budget_plan_regressions.py` (new).

---

## 3.3 — 2026-10-24 — render chain and search statistics

A review of 3.2.1. It fixes the render chain (clipping, limiter order, EQ overs,
limiter delay) and the optimiser's statistics (decisions taken on noise, stages
cut silently by the budget).

### Render chain

- **Volume before the limiter, in one floating-point pass.** The limiter
  used to run inside the effects stage, before the speed change and before
  the volume. pydub applies a gain to the integer samples and saturates
  them, so any positive volume clipped. Measured on a synthetic voice-like
  signal peaking at −1 dBFS: +6 dB clipped 9.1 % of the samples; now none.
  Volume and limiter are now one FFmpeg filter graph (`volume`, then
  `alimiter`, limit 0.99 = −0.09 dBFS). With `vol = 0` the render is the
  same audio as in 3.2.1: bit-identical with the limiter off, identical
  apart from the removed 5 ms delay with it on.
- **EQ boosts can no longer clip.** The EQ stage writes 16-bit audio, so a
  boost could push the peaks past full scale before the volume and limiter
  could act. Measured on the same signal: +4/+4/+4 dB (the 3.2.1 bound)
  clipped 2.0 % of the samples, an earlier fitted EQ of +3.6/+8.3/+9.3 dB
  3.0 %. A later negative volume cannot repair that distortion. A boosted
  EQ is now followed by the limiter; below full scale it changes nothing,
  and cut-only EQ is untouched.
- **No more 5 ms shift.** Without its `latency` option, FFmpeg's `alimiter`
  delays the audio by its 5 ms look-ahead and drops the last 5 ms of every
  sentence (measured with FFmpeg 6.1). The option is used when the
  installed FFmpeg has it (probed once per run), otherwise the old
  behaviour is kept.
- **One render function.** The generator, comparator, validator and
  `test_truncation.py` used to rebuild the chain each on their own, which
  is how they drifted apart (speed missing in one, volume in another,
  limiter misplaced in all). They now share `render_voice_chain()`.
- **The chain says what it does:**

  ```text
  [*]  Limiter: peaks reduced by 5.1 dB              (adds "heavy limiting is audible" above 6 dB)
  [*]  EQ boost reached full scale: peaks limited (they used to clip)
  [!]  Volume +6.0 dB on peaks at -1.0 dBFS (limiter off): they reach +5.0 dBFS and are CLIPPED.
  ```

### Optimiser statistics

#### Noise-aware adoption

Every candidate is scored on one or two sentences with one random draw. Two
settings that sound identical can differ by several hundredths by luck
alone, and 3.2.1 adopted any higher score, even +0.001. Settings walked away
from their starting values on noise.

- **The noise is measured, not assumed.** Conditioning stage: the base
  settings are rendered with 3 more seeds (when `--cond-budget` is at least
  10 generations per conditioning sentence). Sampling stage: the seed screen
  itself (at least 3 seeds). The standard deviation of those scores is the
  draw-to-draw noise of one evaluation.
- **A challenger must clear a bar.** It replaces the incumbent only when its
  gain exceeds `z(1 − α/m) × √2 × sd`, where `m` is the number of challengers
  in the stage (Bonferroni: a stage adopts pure noise with probability about
  α). Floor `sd = 0.005`; `0.010` is assumed when nothing could be measured,
  and the log says so.
- **Seeds versus settings.** Seeds are interchangeable random draws: the
  best one is simply taken. A setting (temperature, rep_pen, top_p, top_k,
  conditioning, decoding) must beat the incumbent beyond the noise.
- **`--adopt-alpha`** (default `0.05`; `1` restores the old "any gain
  wins", for comparison).

Simulated effect (20 full runs, simulated scores in which only the
temperature has a small real effect): 3.2.1 moved the chunk length in 17
runs, the temperature in 12 and `gpt_cond_len` in 9, all on noise. 3.3
moved each of them at most twice in 20.

**Consequence:** with 2 search sentences and a draw noise around 0.03 (the
level of the simulations), a setting needs roughly +0.07 to +0.10 to be
told apart from luck, so the optimiser usually keeps the analyser's values.
That is the honest outcome of a 2-sentence measurement; every run prints
its own measured figure. The bar falls as 1/√n: `--probe-texts 4` divides
it by about 1.4.

#### Budget reporting

- The sampling plan is printed before any model loads, with the budget
  needed to run it in full. With the defaults (5 seeds, 3 kept,
  2 sentences) it can reach exactly 60, the default budget: no margin.
- A stage cut short by its budget says so when it happens, in the summary,
  in the final block and in the result JSON (`truncated_stages`). The
  pipeline repeats it in its recap. Before, `evaluate()` returned in
  silence and the summary read as if the whole schedule had run.
- C5 fills whatever conditioning budget is left by design: reaching the end
  of the budget there is reported as information, not as a cut. C2b, when
  skipped to leave budget to C3/C4, is reported as skipped.
- The result JSON also records `noise` (`conditioning_sd`, `sampling_sd`,
  `adopt_alpha`).

### Tests

- `test_render_search_regressions.py`: 18 new tests. The render tests drive the
  generator's own functions through the real FFmpeg — no clipped sample at
  +6 dB, bursts limited rather than flat-topped, no 5 ms shift, EQ overs
  limited, bit depth kept; the optimiser tests run `xtts_optimize.main()` end to
  end with simulated models — gains within the noise refused, real gains
  adopted, `--adopt-alpha 1` restoring the old rule, cut stages reported live,
  in the summary and in the JSON; the pipeline recap repeats them.
- Four 3.2.1 tests simulated the effects, the speed and the gain as separate
  calls; they now go through the single render function (one of them runs the
  real `render_voice_chain()` and checks its order).
- Each fix was checked by putting its bug back (8 cases): every one makes at
  least one test fail. All 127 tests pass with Python 3.11 and FFmpeg 6.1.

### Upgrading to 3.3

Install the changed files together and keep them next to the other scripts.
The comparator, the validator and `test_truncation.py` render through the 3.3
generator's `render_voice_chain()` and stop with an error against an older one.

**Behaviour changes to expect after upgrading**

- Each sentence is now rendered with the block's seed. A meditation that
  relied on the random state running on from one sentence to the next will
  sound different.
- The limiter now runs last and, when the installed FFmpeg supports it, no
  longer shifts each sentence by 5 ms.
- The optimiser keeps its starting values far more often (see
  [Noise-aware adoption](#noise-aware-adoption)).

`voice_comparator_old.py`, `xtts_studio_old.py` and the generators v20 to
v22 are kept for reference only. The 3.2.1 notes (`LISEZ_MOI_*.md`,
`VALIDATION.txt`, `MANIFEST.json`) and the one-off replay scripts
`recompare_elo.sh` / `recompare_fanny.sh` are superseded by the README and
this changelog, and can be deleted.

---

## 3.2.1 — 2026-10-22 — settings, search and separation

### Shared settings and the generation engine

- `xtts_settings.py`: one lossless format for the GUI, optimiser,
  validator, comparator and generator. `num_beams`, `do_sample` and
  `max_ref_len` survive every export and render.
- Generator: the seed is re-applied for every sentence, as the test tools
  do; long-text splitting is on; conditioning latents are cached per
  reference files and conditioning settings; no silent fallback when
  `xtts_clone.py` is missing.
- `xtts_clone.py`: inputs validated, output sample rate read from the
  model, sampled beam search disabled.

### Optimiser (`xtts_optimize.py`, [Opt])

- Conditioning search before sampling: C0 `max_ref_len` (`--max-ref-lens`),
  C1 `gpt_cond_len`, C2 `gpt_cond_chunk_len`, C2b pairs the sequential
  search cannot reach, C3 `sound_norm_refs`, C4 reference subsets, C5 a
  bounded joint grid. Each combination is checked against its own
  reference cap; requested GPT lengths come back after a short cap wins.
- Sampling: S1 seed screen, S2 temperature response surface, S3
  `rep_pen` / `top_p` / `top_k` combining gains across axes, S4 optional
  beam / greedy probe. The `coord` method no longer mixes one-sentence
  conditioning scores with search scores.
- Hold-out validation on unseen sentences, with its own budget.
- `--result-json` writes the winning block, the selected references in
  order, the texts and the scores; the pipeline reads it instead of parsing
  console text. The winning reference subset follows through to the
  comparator and the presets, and the GUI can restore it.
- `--probe-text-file`, `--holdout-text-file`, `--text`: custom sentences, one
  per line. No English fallback is used to score another language.
- GUI: GPT durations, chunk sizes, conditioning budget, sentence count,
  objective (`identity` / `timbre` / `both`), method (`rsm` / `coord`),
  reference durations and the beam probe are exposed in [Opt]; chunks,
  conditioning budget and reference durations in [Auto].

### Comparator (`voice_comparator.py`, [Cmp])

- `--auto-text` now measures the stretch of the reference that matches the
  transcribed words (word timestamps; zero-duration words grouped with a
  neighbour; complete-segment fallback). It used to compare a 240-character
  clone with the whole reference. An empty transcription is an error, never
  a silent default sentence.
- EQ responses are modelled at the clone's sample rate (24 kHz), not the
  reference's. The 44.1 kHz model is the likely cause of fits such as
  +3.6/+8.3/+9.3 dB.
- `--eq-limit` (default 4 dB) bounds the cumulative gains. Each pass is
  rendered and measured, and rejected if the real spectrum got worse.
- Exports the untouched XTTS output (`--output-raw`) next to the base and
  fitted renders: listen to the raw clone first. If the person is not
  recognisable there, no EQ will make them so.
- `--clone-refs` separates the comparison target from the cloning
  references; `--unseen-text` and `--holdout-text` choose the check
  sentences.
- Refuses to score a clone when the generator's chain cannot be loaded.
- `ltas_match.py`: the three bell gains are no longer re-centred (bells do
  not add up to a constant gain), the residual reported is that of the
  rounded gains actually exported, and the high band is measured from 6 kHz.

### Validator (`voice_validator.py`, [Val])

- New sweep axes: `gpt_cond_chunk_len`, `sound_norm_refs`, `num_beams`,
  `do_sample`, `max_ref_len`, trims, fades, limiter (and every audio
  parameter).
- Invalid combinations are rejected before the models load.
- Blind listening (`--blind`) available from the GUI. The "accent" ranking
  keeps its historical label but is a Whisper intelligibility and
  language-consistency score, not a regional-accent measure.

### Voice separation (`extract_voices.py`, [Vox])

- Solo examples of each person (`--female-ref`, `--male-ref`) take
  precedence over pitch guesses. In the GUI, choosing one switches the method
  to ECAPA; on the command line `f0` refuses them. Thresholds
  `--match-minimum 0.35` and `--match-margin 0.08` are heuristics, not
  probabilities.
- Ambiguous passages go to `_review.wav` instead of the male output; the
  split no longer forces two groups or assumes the higher voice is female;
  F0 sorting follows short stretches of the contour, so a speaker change
  needs no pause.
- `--method sepformer` separates every speech block, mixed ones included,
  in one pass per block. The model works at 8 kHz (about 4 kHz of useful
  band). `--restore-high-band` rebuilds the upper band from the mixture,
  off by default because it can bring the other voice back. For a cloning
  reference, prefer passages where the person speaks alone.
- `--method pyannote` (`--diarization-model`, `HF_TOKEN`) locates turns and
  overlaps; overlapping speech goes to the review file, never to both
  outputs.
- Outputs `_female.wav`, `_male.wav`, `_review.wav` (when needed) and
  `_separation.json`. Existing outputs are never overwritten. Music removal
  no longer forces "vocals only".
- Audio from a video is kept at its native rate (it used to be resampled
  to 16 kHz, which removed everything above 8 kHz).

### Curation, identity and utilities

- `curate_reference.py`: windows never straddle two reference files;
  silence no longer counts as speech; an error replaces the silent "keep
  the single best window"; the output must differ from every reference.
- `speaker_identity.py`: invalid embeddings and cosines are rejected; the
  split-half value is a descriptive anchor, not a ceiling or a percentage
  of fidelity; one ECAPA cache per device and model folder.
- `pron_score.py`: normalised apostrophes, correct WER on an empty expected
  text, no transcription scores 0; described as intelligibility, not accent.
- `vowel_pitch.py`: the MFA cache depends on the audio, the words, the
  command and the model. `apply_pitch_to_clone.py`: annotations apply to
  each occurrence of a word.
- `test_truncation.py` and `test_max_ref_len.py`: per-sentence reports,
  `--xtts-block`, `--keep`; the latter isolates the speaker embedding.
- `prepare_rvc_dataset.py` refuses a non-empty dataset folder and writes a
  manifest; `rvc_convert.py` normalises Applio paths and checks the output.
- `brainwave_studio.py`: segment values validated; the streamed mix is
  scaled from a peak bound and the export aborts rather than clip; empty
  music is rejected (it could hang the render).
- `video2txt.py`: CPU by default, as its help says; the Stop button's
  forced kill works again. `listening_test.py`: input checks; the sign test
  is labelled descriptive for one listener.

### Earlier fixes kept in 3.2.1

The limiter is read from the audio config (it was never applied in the
comparator and validator); speed is applied in the comparator and volume in
the validator; comparator scores reach the presets; `gpt_cond_chunk_len`
defaults to 4 everywhere; the GUI splits path fields tolerantly (spaces in
names, `;` separators).

---

## New command-line options

| Script | Option | Default | Meaning |
| --- | --- | --- | --- |
| `xtts_optimize.py` | `--adopt-alpha A` | 0.05 | chance of adopting pure noise per stage; 1 = any gain wins **(3.3)** |
| | `--max-ref-lens "20 30 45"` | none | search the per-file reference cap |
| | `--result-json FILE` | none | complete winner, references, texts, scores, cuts, noise |
| | `--probe-text-file` / `--holdout-text-file` | built-in | custom sentences, one per line |
| | `--cond-budget`, `--cond-probe-texts` | 24, 1 | conditioning-stage budget and sentences |
| | `--gpt-cond-lens`, `--gpt-chunks` | "6 10 15 20 30", "4 6 8 10" | conditioning candidates |
| `xtts_pipeline.py` | `--adopt-alpha` | optimiser's | passed to the optimiser **(3.3)** |
| | `--eq-weighting a+blend` | `a` | several weightings: further tone fits of the same clone **(3.5)** |
| | `--cond-budget`, `--gpt-chunks`, `--max-ref-len(s)`, `--probe-texts`, `--text`, `--probe-text-file`, `--holdout-text-file` | | passed to the optimiser / comparator |
| `voice_comparator.py` | `--eq-limit DB` | 4 | bound on cumulative EQ gains |
| | `--output-raw FILE` | none | untouched XTTS render |
| | `--raw-clone WAV` | none | fit on an existing untouched render instead of generating one **(3.5)** |
| | `--reference-interval BEGIN END` | whole reference | stretch of the reference to compare with, for `--text` **(3.5)** |
| | `--clone-refs ...` | target | cloning references distinct from the target |
| | `--unseen-text`, `--holdout-text` | built-in | sentences for the final and optimisation checks |
| `extract_voices.py` | `--female-ref`, `--male-ref` | none | solo examples of each person |
| | `--match-minimum`, `--match-margin` | 0.35, 0.08 | ECAPA routing thresholds |
| | `--method pyannote`, `--diarization-model` | 3.1 model | turn-based routing |
| | `--restore-high-band` | off | rebuild SepFormer's upper band (may reintroduce voices) |

`--adopt-alpha` is not in the GUI: GUI runs use the default.

---

## Known limits

- **Zero-shot ceiling.** On the voices tried so far with short references,
  ECAPA identity on new sentences has stayed around 0.6 to 0.7 whatever the
  settings, and the comparator's screening found that post-processing
  changes the tone, not the identity. More clean audio per voice and
  fine-tuning (XTTS, or RVC on top) are the levers left; none of these
  scripts' searches replaces them.
- **Scores are proxies.** ECAPA forgives pitch shifts; the "accent" score
  does not hear a regional accent. Use them to screen, then listen blind
  (`voice_validator.py --blind`, `listening_test.py`).
- **Two sentences are a coarse instrument.** Expect the optimiser to keep
  its starting values unless an effect is large; add search sentences to
  see smaller ones.
- **The adoption bar is optimistic.** It treats the draw-to-draw noise as
  known, but estimates it from 4 renders at the conditioning base, and its
  5 % holds per stage, not per run. In a simulation where no conditioning
  setting has any effect, 50 runs out of 200 still changed at least one of
  them with the default settings, and 60 with reference lengths `20 30 45`
  and a conditioning budget of 48. A Student quantile in place of the normal
  one brought the default case down to 17. Two runs that end on different
  conditioning may differ by chance: judge them by ear.
- **Matching a loud reference.** Level-matching a heavily compressed
  reference (a loudness-normalised web video) drives the limiter hard
  instead of clipping. Watch for "heavy limiting is audible", or set the
  level with `--target-dbfs`.
