import torch
import torchaudio
from audiocraft.models import MusicGen

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT   = "./checkpoints/musicgen-finetuned.pt"

model = MusicGen.get_pretrained("facebook/musicgen-small", device=DEVICE)
model.lm.load_state_dict(torch.load(CKPT, map_location=DEVICE), strict=False)
model.lm.float()

model.set_generation_params(duration=10)
audio = model.generate(["ambient electronic music with deep bass"])  # твой стиль

torchaudio.save("output.wav", audio[0].cpu(), sample_rate=32000)
print("Сохранено: output.wav")
