"""Local XTTS-v2 model bundles; a missing selected model is never replaced silently."""
import json
from pathlib import Path
from types import SimpleNamespace


LAB = Path(__file__).resolve().parents[1] / "Voice_Lab"
FILES = ("config.json", "vocab.json", "model.pth")


def verify(directory):
    folder = Path(directory).expanduser().resolve()
    for name in FILES:
        if not (folder / name).is_file() or not (folder / name).stat().st_size:
            raise FileNotFoundError(f"Incomplete XTTS bundle: {folder / name}")
    return folder


def models():
    for path in sorted((LAB / "Runs").glob("*/export/studio_model.json")):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            yield f"{meta['name']} / {path.parents[1].name[-8:]}", verify(path.parent)
        except (ValueError, KeyError, OSError, TypeError):
            continue


class LocalTTS:
    """The generator accesses synthesizer.tts_model; Validator also speaks labels."""
    def __init__(self, model):
        self.synthesizer = SimpleNamespace(tts_model=model)

    def tts_to_file(self, *, text, file_path, language, speaker_wav, **kwargs):
        from xtts_clone import compute_latents, generate
        model = self.synthesizer.tts_model
        return generate(model, text, language, compute_latents(model, speaker_wav),
                        file_path, **kwargs)


def load_local(directory, device):
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    folder = verify(directory)
    config = XttsConfig()
    config.load_json(str(folder / "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=str(folder), eval=True, strict=True)
    model.to(device)
    print(f"[*] XTTS weights: {folder}")
    return LocalTTS(model), model

