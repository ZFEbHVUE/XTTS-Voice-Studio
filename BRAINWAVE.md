# Brainwave Studio

**by Stéphane "ZFEbHVUE"**

A generator of binaural, isochronic and monaural beats, plus a physically
modelled singing bowl. Runs standalone or as the **[Wav] Brainwave** tab of
XTTS Voice Studio.

> **Technical honesty.** This tool renders the signals accurately — a binaural
> beat is a real binaural beat, an isochronic pulse train is a real pulse
> train. What it **cannot** claim is the effect. See
> [What the evidence supports](#what-the-evidence-supports) before believing
> anything a meditation video tells you, this one included.

---

## What it produces

| Mode | How the beat is made | Headphones | Stereo needed |
|---|---|---|---|
| **Binaural** | Two close tones, one per ear; the beat is built by the brainstem | **required** | yes |
| **Isochronic** | The tone itself is switched on and off | no | no |
| **Monaural** | The two tones are mixed *before* the ear — a real acoustic beat | no | no |
| **Bowl** | Independent vibration modes with their own decays and beats | no | no |

**On speakers, binaural becomes monaural.** The two channels mix in the air, so
the phase difference the brainstem needs is destroyed. Measured: summing a
binaural render to mono gives monaural to within 10⁻¹⁶. If your listeners use
speakers or a mono Bluetooth device, use isochronic.

---

## The session model

Everything is built from **segments**. A session is a list of them, rendered
end to end with a crossfade at each join.

**The rule: everything you set on the left panel is captured by `+ Add`.**
Whatever `Play` previews is exactly what the segment will store — mode,
carrier, beat, duration, duty, stereo offset, beat level, rotation, drone,
noise, ducking, tuning, and the segment's own music with its level.

### Building a session

1. Set the tone and its music on the left
2. **`Play`** — you hear precisely what the segment will contain
3. **`+ Add`** — the segment stores all of it, and the music panel clears so
   the next segment does not inherit the file by accident
4. Repeat
5. **`Set GLOBAL music`** — the bed that plays under the whole session, on
   top of whatever music individual segments carry

**Click a segment** to load all of it back for editing, then **`Update`**, or
**`− Del`** to remove it.

### Keeping and sharing a session

| Button | What it does |
|---|---|
| `Paste (import)` / `Copy (export)` | move a session through the clipboard |
| `Save...` / `Load...` | keep one as a readable `.seg` file |

Pasting or loading into a session that already has segments asks whether to
**add** them after the existing ones or **replace** the list — building a long
session out of shorter saved pieces is the obvious use.

**Music travels with the session.** Each segment keeps its own music and level,
and the global music is written on a last line of the `.seg`:

```python
global_music = {"music": 'nidra_bed.wav', "music_level": 0.5}
```

**A segment's music loops by default.** A file shorter than its segment starts
again until the segment ends (the seam is blended over 50 ms). Untick **Loop**,
next to the music's X button, to play it once and then leave silence — the way
to put a spoken phrase in a segment. It is saved as `"music_loop": False`.

**Crossfade and fades.** Under the segment list, **Crossfade (s)** (2 by default)
is the overlap between two segments, **Fade (s)** (3) the fade at both ends of
the session. A crossfade of **0** joins the segments end to end: each one
starts exactly where the previous one stops, and the total shown follows it.
With 2 s, a segment starts 2 s before the previous one ends, inside a fade-in.
Both are saved in the `.seg` when they differ from the defaults:

```python
session = {"crossfade": 0, "fade": 0.5}
```

Loading (not adding) a `.seg` sets the two fields; a `.seg` without the line
gets the defaults.

A music file stored in `Brainwave_Presets/Music/` is written **relative** to
that folder, so the same `.seg` opens on every machine where the repository is
cloned. On load a path is looked for as written, then in the Music folder, then
next to the `.seg`, then by file name alone in the Music folder — which also
rescues older sessions saved with an absolute path from another machine. Files elsewhere in the repository —
`Ambient_Musics/`, `Punctual_sounds/` — are written relative to the repository
root (`"Ambient_Musics/Pure_Theta_4_7hz.mp3"`) and found the same way. A
missing file is named in the status bar. When sessions are **added** together,
the global music already in place is kept.

**Global music level, per segment.** One dB box and an **Apply** button, next
to *Set GLOBAL music*. Select a segment: the box shows the global music level
under that segment (`(segment 2)` beside it). Set a value — typing or arrows —
then **Apply** (or Enter): only that segment changes. Nothing is written before
Apply; clicking another segment just reloads the box with that segment's value.
The segment's line shows `global -12dB`, the level glides across the crossfade
at each boundary, and it is saved in the `.seg` as `"global_level"`. With no
segment selected, Apply sets the session level, used by every segment that has
no level of its own. **Apply to all** puts the box's value on every
segment and as the session level — the way back to a single level.

**Global music level, once for the whole session.** Choose **Set GLOBAL music**,
then **Apply to session...**. The first time, the dialog takes its starting
values from the global music row. Later it reopens the saved session settings.
Select **Second level**, the profile and its timing, then **Apply to session**.

| Action | Where the global music curve runs |
| --- | --- |
| **Apply** with a selection | Once under the selected segment |
| **Apply to all** | A fresh curve under each segment |
| **Apply to session...** | One curve from the first to the last sample of the assembled session |

Overlapping seconds are counted only once. The curve keeps going when the
source file loops. It affects the global music only. **Use session envelope**
switches back and forth without losing either set of values; applying a local
edit switches back to segment playback. On a segment line, `global: session
envelope` means the session curve is the one you hear.

- **Across session** stretches the chosen profile over the mixed timeline.
  Three 10 s segments with 2 s crossfades are 26 s in total. A 20/60/20
  trapezoid plays once as 5.2 + 15.6 + 5.2 s.
- **Fixed seconds** keeps the specified times when the session length changes.
  A trapezoid with 2 s attack and 2 s release is 2 + 22 + 2 s in that same
  session. The plateau alone changes. For other shapes, set a duration and
  place the transition at the start, center or end. The endpoint levels hold
  outside the window. An impossibly short session reports the required time.

A saved global music record can look like:

```python
global_music = {"music": "Global/session_demo_chord.flac", "music_level": 0.25,
                "scope": "session", "session_envelope": {"level": 0.45, "level2": 0.02,
                "shape": "trapezoid smooth", "attack_s": 2, "release_s": 2}}
```

In a percentage-based trapezoid use `"timing": "7/78/15"` in place of the two
times. A fixed end ramp uses `"shape": "ramp", "span_s": 8, "anchor": "end"`.
The saved gains are linear; the controls display dB. Older files without
`session_envelope` use the segment levels as before. See the listening presets
[A: per segment](Brainwave_Presets/Sessions/Global_envelope_A_segments.seg) and
[B: whole session](Brainwave_Presets/Sessions/Global_envelope_B_session.seg).

Choosing a global music puts its level on every segment already in the list,
and every segment added afterwards starts at the session level: each line shows
`global -5dB` as soon as a global music is loaded. *Remove global* removes the
level from every segment, so it disappears from the lines and from the `.seg`.

The global music is one continuous layer: in *Play session* and *Generate
audio* it runs on across segment boundaries, never restarting at a new segment
(it only loops when the file itself ends). *Play* on a single segment starts it
where it will be when that segment plays in the session.

*Update* stores the panel as it is, music level included: load a segment,
lower its music after listening, *Update*. Removing the music with the panel's
**X** then *Update* removes it from the segment. The global level set with
*Apply* is kept. On each line the segment's own music comes first, the global
level last.

**Hear global music.** Next to *Play*, this box adds the global music to the
segment preview, at the level it will have under that segment, and to *Play
session*. Unticked, both previews leave it out. *Generate audio* always
includes it: it is part of the session.

Everything a segment carries is written out, not just the first few fields: a
measured bowl, a rotation, a per-segment drone or a forced band all come back as
they were. Only values that differ from the default are emitted, so a plain
segment stays one readable line.

The list shows only what is actually set. A segment carrying measured bowl modes
says so, because the main panel's carrier and beat are not read at all in that
case:

```
bowl | 6 modes 473Hz+ Delta 1 ramp | 300s | beat -10dB | rot 6.0/min
bina | 400Hz | 6.0Hz | 600s
```

## Levels

Beat, per-segment music and global music all run from **0 to −80 dB**, with a
numeric entry beside each slider for exact values. Each can also move during its segment
(see *Second level and shape* below).

Why −80 and not −100: a 16-bit WAV has its noise floor at −96 dBFS, so below
about −90 the signal no longer exists in the file. −80 is already inaudible
while remaining representable.

### Second level and shape

Beat level, Music level and the global music under a segment can each **move
during the segment** instead of staying put. Tick **Second level** under the
slider, set the second value and choose the shape:

| Shape | Over the segment (first value = the slider above) |
|---|---|
| `ramp` | first -> second, a straight line in dB (rising or falling) |
| `triangle` | second -> first at mid-segment -> second |
| `gaussian` | the same, bell-shaped (sigma = 1/6 of the segment) |
| `high-pass` | second, rising to first by mid-segment, then held |
| `low-pass` | first, held to mid-segment, then down to second |
| `trapezoid` | second → first, hold first, then return to second; straight slopes in dB |
| `trapezoid smooth` | the same plateau, with raised-cosine edges that meet it with zero slope |

For either trapezoid, **Timing %** divides the segment into attack, hold and
release. There are still only **two levels**. The first is the plateau; the
second is the level at both ends. A higher second level produces a dip.

| Timing % | 10-second segment | 3-minute segment |
| --- | --- | --- |
| 20/60/20 (default) | 2 + 6 + 2 s | 36 + 108 + 36 s |
| 10/80/10 | 1 + 8 + 1 s | 18 + 144 + 18 s |
| 20/70/10 (shorter release) | 2 + 7 + 1 s | 36 + 126 + 18 s |

There are 16 preset splits, including symmetric (1/98/1, 5/90/5, 25/50/25,
40/20/40) and asymmetric choices (5/75/20, 10/60/30, 30/60/10). **Custom...**
accepts any three whole percentages adding up to 100, with positive attack
and release (e.g. 7/78/15). It works for beat, segment music and global music.
The label tracks the profile name, its levels and applicable phase lengths
as soon as the choice or value changes.
The beat, segment music and global bed may use different timings. The optional
`tone_timing`, `music_timing` and `global_timing` keys store a preset such as
`"10/80/10"`; a missing key means 20/60/20 for a trapezoid. Existing shapes
ignore timing. The strings `"trapezoid"` and `"trapezoid smooth"` are the same in
the menu and in a .seg file. Session fade and crossfade are applied separately.

To compare by ear, open
[`Trapezoid_AB_4x10s.seg`](Brainwave_Presets/Sessions/Trapezoid_AB_4x10s.seg).
The same steady chord and the same two levels play four times, with no master
fade or crossfade: smooth 20/60/20, smooth 10/80/10, linear 20/60/20 and
linear 10/80/10. Use **Play session** for the original timing.

High- and low-pass are drawn like the Bode plot of a first-order filter, with
time standing for log-frequency: a flat part, a knee at mid-segment, a straight
slope in dB. Every curve is computed in dB, so a ramp sounds even rather than
sagging. A second value above the first turns the shape over (a triangle
becomes a dip). Unticked, the level is constant, as before.

The label beside the row says what will happen (`triangle: -30 -> -12 -> -30 dB`)
and the segment's line shows both values and the shape (`beat -12/-30dB tri`,
`music bed.wav -6/-24dB lp`). In the `.seg` each level gets two optional keys,
written only when the second level is on:

```python
{"mode": "binaural", "carrier": 200, "beat": 6, "duration": 300,
 "tone_level": 0.251, "tone_level2": 0.0316, "tone_shape": 'triangle',
 "music": 'Global/bed.flac', "music_level": 0.5, "music_level2": 0.063, "music_shape": 'low-pass',
 "global_level": 0.5, "global_level2": 0.1, "global_shape": 'high-pass'}
```

**Global music.** The row under *Set GLOBAL music* holds the second level of
the global music under a segment. Like the level itself it is written by
**Apply** (the selected segment) and **Apply to all** (every segment, unticked:
removed from every segment). In this mode the fallback for segments without a
level of their own stays constant. Across a crossfade the level
glides from where the previous segment's curve is to where the next one's is.

**Drone and noise** ticked under `also:` follow the moving beat level too.

**Previews.** For segment-local curves, *Play session*, *Generate audio* and *Export* run each shape over
the whole segment. *Play* runs it over what it renders: with **Loop (preview)**
that is 12 s, so the shape is squeezed into the preview (the status bar says
so). An active **session envelope** keeps its real time even in the 12 s
preview: selecting a later segment plays or exports that part of the global
music and its envelope, starting at the segment's position in the session.

**Headroom.** A level that rises during its segment is counted at its peak, so
the export stays inside full scale.

### Why the beat sits far below the music

Commercial "theta meditation" tracks put the beat **18–25 dB under** the music,
which is why you never hear it as a test tone. The label shows the gap:

```
Beat level (dB)   [──●──────]  -22.0   under the music
Music level (dB)  [───────●─]   -3.0   (+19 dB vs beat)
```

Aim for **+15 to +25 dB** in favour of the music for that style. Put the
carrier on a note of the music (via `Tuning`) and the two fuse into a chord
instead of coexisting.

### `also: ☐ drone ☐ noise`

Beat level normally attenuates **only the beat**. Drone and noise keep their own
levels — so pushing the beat down leaves you hearing nothing but the drone, and
since the drone is the same in every mode, binaural / monaural / bowl all sound
alike. Measured, with beat at −20 dB, drone 0.30, noise 0.10:

| drone | noise | overall level |
|---|---|---|
| ☐ | ☐ | **−4.9 dB** — the beat vanishes under an unchanged drone |
| ☑ | ☐ | −15.5 dB |
| ☑ | ☑ | **−20.0 dB** — the balance you set is preserved |

Tick them to move the whole tone bed together: set your mix at 0 dB, then push
it under the music in one gesture.

Note the asymmetry — ticking **drone** changes almost everything, ticking
**noise** almost nothing. The drone is the real masker: it is tuned to the
carrier and sits on top of the beat.

---

## Rotation

A slow pan of the stereo image, in turns per minute, with a depth control.

Constant-power law (cos/sin): the two gains always satisfy `gl² + gr² = 1`,
measured at 0.0000 dB of variation. A linear pan would lose 3 dB in the middle
and pulse audibly at slow speeds.

- **0.5–3 turns/min** — gentle, hypnotic
- **above 4** — reads as an effect

The phase carries across segments, so two consecutive parts at the same speed
keep turning smoothly instead of snapping back to centre (verified to 4×10⁻¹⁶
against a continuous render).

### Stereo offset (isochronic only)

Shifts the *pulses* between the ears rather than panning. At 180° the channels
are fully decorrelated (measured correlation 0.000) and the sound seems to turn
inside the head — but a mono sum loses 3 dB, so it partly cancels on speakers.
90° is gentler and usually more musical.

This is a **spatial effect, not a stronger stimulus**. Nothing focuses inside
the skull: a 6 Hz modulation has a wavelength of about 57 m, far too long to be
focused in a 20 cm head. (Techniques that *do* reach deep structures —
temporal interference stimulation, focused ultrasound — use electric fields or
500 kHz carriers, not headphones.)

---

## The singing bowl

A real bowl is **not** a harmonic series. Its modes sit at frequencies that are
not integer multiples of the fundamental, each with its own decay, and — because
a hammered bowl is never perfectly circular — each mode splits into a close pair
whose interference gives that slow pulsing. So each mode has **its own beat
rate**.

### Editing a bowl

Select mode **Bowl**, then **`Edit bowl…`**. One row per vibration mode:

| Column | What it is |
|---|---|
| `freq_hz` | the mode's frequency — the only required field |
| `amp` | its loudness relative to the strongest mode |
| `decay_s` | how long it rings; higher modes die first |
| `beat_hz` | **this mode's own** beat rate |
| `beat_dB` | how strongly it beats. 0 = full, −6 ≈ 74 %, −20 ≈ 36 % of modulation depth |
| `delivery` | `mono` two tones summed · `bina` one per ear · `iso` the tone gated |
| `band` | force the beat onto delta/theta/alpha/beta/gamma instead of the measured value |
| `ramp_hz` | beat target at the end of the segment, 0 = steady |
| `duty` | gate width — **iso only**, greyed otherwise |
| `stereo` | gate offset between the ears — **iso only** |
| `rot/min`, `depth` | this mode's own slow constant-power pan |
| `strike_s` | this mode's own strike period in seconds — 0 = struck with the whole bowl |
| `offset_s` | delay before this mode's first strike |
| `note → freq` | pick a named frequency (any tuning × chakra, or a Solfeggio) to fill `freq_hz` |

Every row is independent: one partial can beat binaurally in theta while another
pulses isochronically and a third simply rings.

`Save…` and `Load…` write a readable `.bowl` file, so a measured instrument
outlives the segment it was used in. The **Name** field travels with the bowl:
into the `.bowl` file (`# name: …` on the first line), into the segment and into
the `.seg` (`"bowl_name"`), and it shows in the session list. Presets and
analysed recordings fill it in automatically. Three starting presets (small / medium /
large), `+ row` to add one, `✕` to remove one, `Check` to see what was
understood before applying, `Clear` to return to the ratio-based bowl.

Short tables still work: a 4-column list — or a bare column of frequencies read
off a phone analyser — parses fine, the later fields taking the values that
reproduce the plain measured behaviour.

### Several bowls in one segment

A segment holds one table of modes, of any length — so several bowls are just
their rows one after the other. By default they are all **struck together**,
every longest-decay seconds: a struck chord.

Give a bowl's rows a `strike_s` and they get their own pace; `offset_s` delays
the first strike. For example a root bowl every 30 s from 0 s and a heart bowl
every 20 s from 7 s. Explicit strikes also let the previous strike keep ringing
when the next one lands, as a real bowl does, and each new strike gets a 4 ms
attack instead of a hard restart.

Rows with `strike_s` and `offset_s` at 0 behave exactly as before — old `.bowl`
and `.seg` files render sample-for-sample identical.

### Measuring a real instrument

**`Analyse a WAV…`** reads a recording and fills the table. It handles two very
different kinds of sound and picks between them itself:

| | What it is | What is measured |
|---|---|---|
| **struck** | a bowl hit once and left to ring | frequencies, each partial's decay, its beat |
| **drone** | a held note — didgeridoo, saxophone, tanpura, a bowl played with the mallet | frequencies and amplitudes over the steady part, the breath as each mode's beat |

They need separate readers because the struck one fits the slope of each
partial's decay, and a held note has no decay to fit: the fit fails, falls back
to 30 s, and the frequencies end up measured on an attack that never happened.

The choice is measured, not guessed — time spent near the peak, the start/end
ratio, and how long the sound takes to reach full level. The third matters: a
bowl with a very long ring looks flat over a short take and would otherwise
pass for held. The verdict is printed, and the small **struck** and **drone**
buttons force it either way.

**Method.** For a struck sound, the spectrum of the whole take gives the
frequencies; each mode is then band-pass filtered on its own and its envelope
followed — the slope of log(envelope) is the decay, the residual ripple is that
mode's beat rate. For a held one, the same peaks are read on the steady part
only, amplitudes are averaged over it, and decays are set long on purpose since
there are none to measure.

Validated against synthetic instruments with known values:

| Instrument | Real | Measured |
|---|---|---|
| Bowl | 256.0 Hz, decay 20 s, beat 0.90 | **256.4 Hz, 22.2 s, 0.87** |
| Bowl | 704.0 Hz, 8 s, 2.10 | **705.1 Hz, 7.9 s, 2.06** |
| Didgeridoo | 73 / 146 / 219 Hz, breath 4.0 Hz | **exact, breath 3.93 Hz** |
| Saxophone | 233 / 466 / 699 Hz | **234.4 / 467.4 / 700.4 Hz** |

Modes below **2 %** of the strongest are dropped: that far down the reader is
picking up measurement noise rather than the instrument, and those rows arrive
with tell-tale nonsense — a 1700 Hz partial ringing for 30 s, or the same mode
found twice a few Hz apart. On a real recording this took a 16-row table back to
the 8 modes that carry the sound. The threshold is editable and works on the
table as it stands, so raising it and lowering it again brings every mode back.

**For a good recording:** one note. Let it ring for a struck sound, hold it for
a drone, and keep the file free of anything else. A phrase that changes pitch
mixes several fundamentals and the analysis means nothing.

Note that a drone reading gives you the instrument's harmonic colour, not the
instrument: the attack, the vibrato and the breath movement that make a
saxophone recognisable are not there. For a meditation bed that is exactly what
is wanted; as an imitation it is not.

### Ramps restart with each strike

A ramp set in the table (`beat_hz` → `ramp_hz`) completes once per strike, on the
same period as the envelope — not spread over the whole segment.

That distinction cost an evening. `Play` with `Loop` renders only 12 s and
repeats them, so the full ramp was obvious there; the same ramp in a 300 s
segment took five minutes and was inaudible. The preview was promising something
the segment never delivered, which made Play and Add sound like different
instruments. Measured after the fix: identical behaviour in a 12 s and a 300 s
segment, and identical across preview, session and export.

### A sequence of chakras

**`Add all 7`**, beside the chakra buttons, appends one segment per chakra in
order, at the frequencies of the selected tuning. **`Add all 9`** does the same
with the nine Solfeggio frequencies, labelled by frequency because 174 and 285
match no chakra in any convention.

Every other setting on the left is kept, and the panel is put back where you
left it afterwards.

**A sequence, not a sweep.** A bowl does not change pitch while it rings — its
frequency comes from its geometry — so a glissando would sound like a speeded-up
tape rather than like a set of bowls.

#### With a measured bowl loaded

Measured modes override the carrier, so the chakra buttons would otherwise have
no effect. Instead the bowl is **transposed** onto each step: everything scales
by one factor, which is the same as playing bowls of different sizes from the
same workshop.

| | Behaviour |
|---|---|
| Ratios between modes | **unchanged** (verified identical to 0.002) |
| Mode frequencies, measured beats, decays | scale with the factor |
| A beat forced onto a band | **kept** — it was chosen, not measured |
| `beat_dB`, `duty`, `stereo`, rotation | **kept** — choices too |

Past a factor of **2** a confirmation appears: beyond that the measured decays
and beats no longer describe the real bowl.

Note that `Add all 7` gives every segment the same level. For a session where the
level should climb from one chakra to the next, write the `.seg` by hand or
generate it — the file format carries a level per segment.

## Parameter checks

A live advisory line reports settings that cannot produce what they claim. The
thresholds come from the mechanism of perception, not from taste.

**Carrier above ~1000 Hz in binaural mode** — the brainstem phase comparison
that creates the beat stops working there, so there is no beat at all. Outside
300–600 Hz it still works, less distinctly (Oster, 1973).

**Beat above 30 Hz in binaural mode** — the two tones stop fusing and are heard
separately. Gamma-range work (40 Hz) uses click trains or flicker, i.e.
**isochronic** delivery. The tool says so and points you to the right mode.

**Sessions under 5 minutes** — published protocols typically run 10–30 minutes,
and effects are measured after several minutes of exposure.

Note that the **Solfeggio** tuning reaches 963 Hz for Crown, which is at the
edge of the usable binaural range, and that the **Gamma** band preset at 40 Hz
is outside it entirely.

---

## What the evidence supports

The entrainment hypothesis — brainwaves synchronising to the beat — **remains
contested**. A 2023 systematic review of 14 studies found 5 supporting it, 8
contradicting it, 1 mixed, and concluded the question cannot be settled yet.

A 2025 randomised study across 16 configurations did find reliable entrainment,
but benefits appeared only for particular combinations of frequency, carrier,
masking noise and timing — wrong settings gave no effect, or reversed it.

Clinical effects are better documented than the mechanism: a 2025 meta-analysis
of 15 randomised trials (over 1000 surgical patients) found reduced anxiety and
post-operative pain versus non-binaural control audio. Whether that works
through entrainment or through something else is not established.

**Chakra and Solfeggio frequencies** are a tuning convention offered here for
composition. They have no measured physiological basis. The presets are
starting points, not protocols.

### What is actually well established

That the auditory cortex follows a rhythmic stimulus is not in doubt — it is the
steady-state response, measured and reproducible. But that is a **sensory
response**, not a change of brain state.

Hippocampal theta, the rhythm these tools invoke by name, is generated by a
dialogue between the medial septum and the hippocampus, riding on resonant
membrane currents and rhythmic inhibition. It is **electrical and local**;
sound is a **mechanical wave** in air. A 6 Hz sound envelope and 6 Hz ionic
currents in the hippocampus share nothing but the number.

If you want theta for real, the levers with evidence behind them are
behavioural: locomotion, memory encoding, and **slow breathing** — around 6
breaths per minute hits the baroreflex resonance and measurably shifts autonomic
balance. A guided meditation that paces breathing acts on a documented
mechanism; the sound bed makes it pleasant and holds attention, which is not
nothing, but is not the same claim.

---

## Empty fields

Every numeric field tolerates being emptied. A `DoubleVar` bound to an Entry
raises as soon as the box is cleared, and each button reading it dies with it —
clearing `Duration` to retype it used to make `+ Add`, `Play`, `Export` and
`Generate audio` all throw. Reads now fall back to a default, write it back into
the field so the value used is visible, and say which field was empty:

```
Duration was empty -- using 300.
```

---

## Requirements

| Package | Why |
|---|---|
| **NumPy** | synthesis | 
| **soundfile** | reading and writing audio |
| **Tkinter** | the interface (usually preinstalled) |
| **pygame** | audio preview only — export works without it |
| **ffmpeg** | MP3 / FLAC / OGG output |

```bash
pip install numpy soundfile pygame
sudo apt install ffmpeg          # optional: non-WAV output
```

**No sound card, no preview.** On a headless machine (a compute server, WSL
without an audio server) the preview cannot open a device and says so —
`Export / Generate audio still work without it`. Generate there, listen
elsewhere.

---

## Plain-text labels

Buttons use plain words (`Up`, `Down`, `Del`, `Save...`) rather than symbols
or emoji. A Tk built without Xft -- the default in many conda environments --
only has the old X11 core fonts and shows symbols such as ▲ or ♪ as garbage,
so a label that looks fine on one machine can be unreadable on another.

## Files

| File | Role |
|---|---|
| `brainwave_studio.py` | everything: engine, interface, standalone entry point |
| `Brainwave_Presets/Bowls/` | default folder of the bowl `Save…` / `Load…` dialogs |
| `Brainwave_Presets/Sessions/` | default folder of the session `Save…` / `Load…` dialogs |
| `Brainwave_Presets/Music/` | default folder of every music dialog (segment music and global music) |
| `Ambient_Musics/` | default folder of *Generate audio* and *Export*: rendered beds land where the voice pipeline picks up background music |

All of them are taken from the copy of the repository the script runs from (never the working directory), sit next to `Python_Scripting/` and are created on first use; the
dialogs only start there, any other folder still works.

It runs both ways: `python brainwave_studio.py` for its own window, or as a tab
inside XTTS Voice Studio, which passes it a frame instead. Window-only calls are
skipped in the second case.

---

## Notes for future work

Three paths render audio: `render()` for a single preview, `build_session()` for
the session preview, and `stream_session()` for export. **Any new option must be
wired into all three.** Bugs from adding one on the preview path only:
`tone_level` ignored on export, peak normalisation cancelling the beat level in
three places, the bowl envelope missing from the streaming generator, and
`level_drone` crashing the export.

**Never leave two definitions of the same function.** Rewriting
`transpose_bowl_modes` and `analyse_bowl_wav` at the top of the file instead of
in place left the stale versions further down, and Python keeps the last one —
so a fix that measured correctly in isolation did nothing in the app. It
happened three times.

**Build the text before opening the file.** `open(path, "w")` truncates at once,
so a failure while formatting leaves a 0-byte file behind. That is exactly how
`Save…` produced empty `.bowl` files while `bowl_modes_to_text` still expected
the old 7-field mode.

**Peak normalisation on a mix silently undoes every level the user set.** Only
sources may be normalised — each generator to unit amplitude before its level is
applied. The finished mix is touched only when it would clip, and it says so.
This is also why the `amp` column of a bowl is relative: the bowl normalises its
own mix, so all four modes at 0.01 sound exactly like all four at 1.0. The
overall level is `Beat level (dB)`, which is applied afterwards and is not
normalised.

**Check the sign of a level formula against a table.** `beat_dB` was inverted:
`gb + (1-gb)·g` instead of `(1-gb) + gb·g`, which made the modulation curve
V-shaped — 100 % at 0 dB, 50 % at −6, and back to 99.7 % at −50. Asking for
almost no beating gave the most. A five-line table of measured values would have
caught it immediately.
