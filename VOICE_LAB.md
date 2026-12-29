# Voice Lab

Fine-tune XTTS on one voice, compare the result with the original model, and
bring a clone's pitch and range to its reference. Everything runs locally.
Training needs the coqui-tts 0.28 environment (`xtts028`); Match prosody and the
extra scores also work with TTS 0.22.

Only train on a voice whose owner agreed to it. `Voice_Lab/` holds the
recordings, the corpora and the weights: it is in `.gitignore`, keep it there.

## Choosing the model

**XTTS model**, under the player, applies to every tool started from the Studio
([Gen], [Auto], [Opt], [Cmp], [Val]). **Original XTTS-v2** is the default. One
render uses one model for all its voices. A preset or a `.med` project saves the
model's folder; if that folder moved, use **Open...** on its `export` folder and
save the preset again. A selected model that is missing stops the tool: it is
never replaced silently.

The `{}` and `[]` blocks found with the original model do not carry over. Run the
pipeline again with the trained one.

## Training ([Train] Voice)

Pick an **Action**, then **Run selected action**.

1. **Check environment**: imports and device. Downloads nothing, trains nothing.
2. **Prepare clips**: recordings of one person, one language, no music. They are
   cut into 3.05 to 11 s clips and transcribed with Whisper. A ready-cut clip can
   bring its own `.txt` with the same name. Each run makes a new folder in
   `Voice_Lab/Corpora`.
3. Review: listen to each clip, correct its words, **Save row**. `train` teaches,
   `eval` validates, `skip` drops the clip. Come back later with **Load TSV**.
4. **Check corpus**: levels, lengths, duplicates, and texts present on both sides.
   Four training clips and one validation clip are the minimum. Below 5 minutes
   of training audio, expect overfitting: it only tests the workflow. Tens of
   minutes of varied sentences are a better start.
5. **Train GPT**, once **Transcripts reviewed** is ticked. Each run makes a folder
   in `Voice_Lab/Runs` with a copy of the base model, the checkpoints and
   `export`. Allow 12 to 15 GB of disk.
6. **Compare models** (A original, B trained, on your sentences) and **Compare
   references**.

| Memory profile | What is trained |
|---|---|
| Full GPT | The whole GPT. Best choice on a large card |
| Low VRAM | The last GPT block, output norms and audio head: 13.7 of 518 million parameters. Batch 1. For cards around 4 GB |
| CPU (slow) | Same parameters as Low VRAM, without CUDA |
| Auto | Low VRAM when less than 8 GiB are free, else Full GPT |

First settings to try: 3 epochs, batch 1, accumulate 4, LR 5e-6. More epochs do
not solve a memory error; a lighter profile does.

### Compare references

Reads the first `eval` clip's sentence eight times: two models, two references,
two seeds. **R** is the real recording.

| | Original | Trained |
|---|---|---|
| Start of the recording, or first training clip | A | B |
| Training clip closest to the voice's average (ECAPA) | C | D |

A/B and C/D show what training changed; A/C and B/D show what the reference
changed. Levels are matched for listening. It is one sentence: confirm a choice
with **Compare models** on sentences the model never saw.

## Match prosody

XTTS often reads higher or flatter than the person. `prosody_match.py` moves the
pitch curve with Praat overlap-add; the timbre is left alone and no sample of the
reference is used. It does not fix pronunciation or identity.

- **[Pit]** compares one take with one real recording. **Open Voice Lab pair...**
  loads a take from Compare references with its recording. Tick **Same words**
  only when both say the same sentence: the pitch is then matched locally, up to
  32 s. Otherwise only the median and the range are used. The result is a new
  `_prosody.wav` with a JSON report.
- **[Auto] Pipeline**: an extra WAV beside each tone fit. The scores and the blocks
  still describe the original take.
- **[Gen] Match prosody per voice** (`--match-prosody`, `--prosody-strength
  1..100`): every sentence, after take selection, before the pauses and the bed.

In [Gen] the correction applies to the voice, not to each sentence on its own:

- the voice's centre is the median pitch of its sentences so far. Its distance to
  the reference is removed;
- a sentence keeps its own distance to that centre, up to 1 semitone, and its own
  range between 0.75 and 1.33 times the reference's;
- a sentence already within 0.35 semitone of its place, with a range in those
  bounds, is not touched;
- pauses are never changed: the script and the speed of the `[]` block set them.

Measured on the 68 sentences of a real script, with the voice as its own reference:

| | Sentence medians | Spread between sentences | Left untouched |
|---|---|---|---|
| Before | 196 Hz (target 195) | 1.47 st | |
| Each sentence to the reference median | 195 Hz | 0.20 st | 1 / 68 |
| As shipped, 100 % | 195 Hz | 0.78 st | 34 / 68 |
| As shipped, 50 % | 196 Hz | 1.11 st | 35 / 68 |
| Same voice raised 3.4 st, 100 % | 239 -> 200 Hz | 1.46 -> 1.54 st | 1 / 68 |

The first sentences of a script have little to compare with and land close to the
reference median. Processing takes well under one second per second of voice.

## Extra scores

Off by default; the ticks beside the model list turn them on.

- **Prosody + acoustics**: pitch, range, movement, endings, pace and pauses against
  the reference, plus a finer spectral profile.
- **WeSpeaker + ECAPA**: a second speaker model. The first use downloads 26.5 MB,
  checked by SHA-256; `XTTS_STUDIO_WESPEAKER_PATH` gives a local file.

They change the ranking in the optimiser, the fidelity audio search and Takes per
phrase. The ASR and identity guards stay. Scores made with and without them do not
compare. The weights are engineering choices, not similarity percentages.

**Compare passages from one file** (`--compare-passages`) tries two or three
separate 6 to 12 s passages of a single reference, for up to 30 more renders.
**Voice match + auto budgets** turns on all of the above with a 3 dB EQ limit.
