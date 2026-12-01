"""Warnings about the audio a voice is cloned from (3.11.1).

Seen with the voice "Mo": it was cloned from speaker_1.wav, the 10 s listening
sample that Who speaks? writes, curated down to 8.9 s, instead of from the
13 minutes of that voice that Separate extracts. Nothing said so. These checks
are warnings, never errors: a short reference can be a choice.
"""
import os
import re

SHORT_REFERENCE_S = 15.0
_SAMPLE = re.compile(r'speaker_\d+(?:_listen)?(?:_curated)?\.wav', re.I)


def listening_sample(path):
    """True for a Who speaks? listening sample, or a file curated from one.

    speaker_N_listen.wav anywhere; the older speaker_N.wav only inside the
    <source>_speakers folder that Who speaks? writes.
    """
    name = os.path.basename(str(path))
    if not _SAMPLE.fullmatch(name):
        return False
    if '_listen' in name.lower():
        return True
    folder = os.path.basename(os.path.dirname(os.path.abspath(str(path))))
    return folder.endswith('_speakers')


def seconds_of(path):
    """Duration in seconds, or None when the file cannot be read."""
    try:
        import soundfile as sf
        info = sf.info(str(path))
        return info.frames / float(info.samplerate)
    except Exception:
        return None


def reference_notes(files, total=None):
    """Texts to print about the references of one voice; empty when all is well.

    total: seconds of reference audio in all; measured when not given.
    """
    files = [files] if isinstance(files, (str, os.PathLike)) else list(files)
    notes = []
    samples = [f for f in files if listening_sample(f)]
    if samples:
        notes.append(', '.join(os.path.basename(str(f)) for f in samples)
                     + ': a Who speaks? listening sample (about 10 s), not the voice itself. '
                       'Keep the voice with [Vox] Voice to keep + Separate, and clone from that output.')
    if total is None:
        lengths = [seconds_of(f) for f in files]
        total = None if any(s is None for s in lengths) else sum(lengths)
    if total is not None and total < SHORT_REFERENCE_S:
        notes.append(f'Only {total:.1f} s of reference audio. XTTS clones better from '
                     f'20 to 45 s of clean speech of the person.')
    return notes
