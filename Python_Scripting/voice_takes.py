"""Choose a sampled XTTS take for the actual script sentence, after the Studio audio chain."""
import math
import os
import secrets
import tempfile

import numpy as np


class VoiceTakeSelector:
    """Keep the preset take unless a clearer speaker match also passes the ASR checks."""

    # Heuristic margins, in ECAPA cosine and in the project's ASR score.
    minimum_identity_gain = .02
    allowed_asr_drop = .03

    def __init__(self, count):
        if count not in range(2, 6):
            raise ValueError('Voice take selection requires 2 to 5 takes')
        self.count = count
        self.encoder = None
        self.recogniser = None
        self.targets = {}
        self.unavailable = False

    def _ready(self):
        if self.encoder is None:
            from speaker_identity import SpeakerEncoder
            from pron_score import PronScorer
            # XTTS can already fill a small GPU. Both scoring models are reused.
            self.encoder = SpeakerEncoder(device='cpu')
            self.recogniser = PronScorer(device='cpu', model='small')

    def _target(self, fingerprints):
        if fingerprints not in self.targets:
            vectors = [self.encoder.embed(path) for path, _, _ in fingerprints]
            self.targets[fingerprints] = np.mean(vectors, axis=0)
        return self.targets[fingerprints]

    def _measure(self, audio, path, target, text, lang):
        with open(path, 'wb') as handle:
            audio.export(handle, format='wav')
        identity = self.encoder.cosine(target, self.encoder.embed(path))
        asr = self.recogniser.score(path, lang=lang, target_text=text)
        if (not isinstance(asr.get('text'), str) or not isinstance(asr.get('detected'), str)
                or not all(math.isfinite(v) for v in (identity, asr['wer'], asr['score']))):
            raise ValueError('A take could not be scored')
        return identity, asr

    def choose(self, render, fingerprints, text, lang, seed):
        if self.unavailable:
            return render(seed)
        first_seed = secrets.randbits(32) if seed is None else seed
        first = render(first_seed)
        try:
            self._ready()
        except Exception as exc:
            self.unavailable = True
            print(f'[Voice takes] Scorers unavailable. Using single takes for this render: {exc}')
            return first

        lang = lang.lower().split('-')[0]
        with tempfile.TemporaryDirectory(prefix='xtts_voice_takes_') as directory:
            path = os.path.join(directory, 'scored.wav')
            try:
                target = self._target(fingerprints)
                base_id, base_asr = self._measure(first, path, target, text, lang)
            except Exception as exc:
                print(f'[Voice takes] Could not score the preset take (seed {first_seed}): {exc}. Keeping it.')
                return first
            best, best_id, best_seed = first, base_id, first_seed
            print(f"[Voice takes] Preset seed {first_seed}: ECAPA {base_id:.3f}, WER {base_asr['wer']:.3f}")
            for offset in range(1, self.count):
                draw = (first_seed + offset) % (2**32)
                try:
                    candidate = render(draw)
                    identity, asr = self._measure(candidate, path, target, text, lang)
                except Exception as exc:
                    print(f'[Voice takes] Skipped seed {draw}: {exc}')
                    continue
                print(f"[Voice takes] Seed {draw}: ECAPA {identity:.3f}, WER {asr['wer']:.3f}, "
                      f"language {asr['detected']}")
                intelligible = (asr['text'].strip() and asr['detected'] == lang
                                and asr['wer'] <= base_asr['wer']
                                and asr['score'] >= base_asr['score'] - self.allowed_asr_drop)
                if intelligible and identity >= base_id + self.minimum_identity_gain and identity > best_id:
                    best, best_id, best_seed = candidate, identity, draw
        print(f'[Voice takes] Kept seed {best_seed} for this sentence (ECAPA {best_id:.3f}).')
        return best
