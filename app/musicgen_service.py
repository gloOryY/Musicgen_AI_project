import os
from importlib import import_module

QUALITY_PRESETS: dict[str, dict] = {
    "draft": {"use_sampling": True, "top_k": 250, "top_p": 0.0, "temperature": 1.0, "cfg_coef": 3.0},
    "standard": {"use_sampling": True, "top_k": 250, "top_p": 0.0, "temperature": 1.0, "cfg_coef": 5.0},
    "hifi": {"use_sampling": True, "top_k": 50, "top_p": 0.0, "temperature": 1.0, "cfg_coef": 7.0},
}

SAMPLE_RATE = 32000


class MusicGenService:
    _models: dict[str, object] = {}

    @classmethod
    def _load_libs(cls):
        try:
            torch = import_module("torch")
            torchaudio = import_module("torchaudio")
            MusicGen = import_module("audiocraft.models").MusicGen
            return torch, torchaudio, MusicGen
        except Exception as exc:
            raise RuntimeError(
                "Local backend is not installed. Install with: pip install -r requirements-local.txt"
            ) from exc

    @classmethod
    def get_model(cls, model_name: str):
        torch, _, MusicGen = cls._load_libs()

        if model_name not in cls._models:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            cls._models[model_name] = MusicGen.get_pretrained(model_name, device=device)

        return cls._models[model_name]

    @classmethod
    def generate(
        cls,
        prompt: str,
        model_name: str,
        duration_sec: int,
        output_path: str,
        quality: str = "standard",
        seed: int | None = None,
    ) -> str:
        torch, torchaudio, _ = cls._load_libs()

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        model = cls.get_model(model_name)
        params = {**QUALITY_PRESETS.get(quality, QUALITY_PRESETS["standard"]), "duration": duration_sec}
        model.set_generation_params(**params)

        wav = model.generate([prompt])[0].detach().cpu()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)

        torchaudio.save(output_path, wav, sample_rate=SAMPLE_RATE)
        return output_path
