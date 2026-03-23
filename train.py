import os
import json
import torch
import torch.nn.functional as F
import torchaudio
from pathlib import Path
from torch.optim import AdamW
from audiocraft.models import MusicGen

DATASET_DIR = "./dataset/my_music/train"
OUTPUT_DIR  = "./checkpoints"
MODEL_NAME  = "facebook/musicgen-small"
EPOCHS      = 10
LR          = 1e-5
MAX_TOKENS  = 256
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}")

def load_dataset(folder):
    samples = []
    for wav_path in Path(folder).glob("*.wav"):
        json_path = wav_path.with_suffix(".json")
        if not json_path.exists():
            continue
        with open(json_path, encoding="utf-8") as f:
            meta = json.load(f)
        description = meta.get("description", "")
        waveform, sr = torchaudio.load(str(wav_path))
        if sr != 32000:
            waveform = torchaudio.functional.resample(waveform, sr, 32000)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        samples.append((description, waveform))
    return samples

print("Загружаем датасет...")
dataset = load_dataset(DATASET_DIR)
print(f"Треков: {len(dataset)}")

print(f"Загружаем модель {MODEL_NAME}...")
model = MusicGen.get_pretrained(MODEL_NAME, device=DEVICE)
lm = model.lm.float()
model.compression_model = model.compression_model.float()

# Заморозка: обучаем только последние 4 слоя + linears
for param in lm.parameters():
    param.requires_grad = False

total_layers = len(lm.transformer.layers)
for layer in lm.transformer.layers[total_layers - 4:]:
    for param in layer.parameters():
        param.requires_grad = True

for linear in lm.linears:
    for param in linear.parameters():
        param.requires_grad = True

trainable = sum(p.numel() for p in lm.parameters() if p.requires_grad)
total     = sum(p.numel() for p in lm.parameters())
print(f"Обучаемые параметры: {trainable:,} / {total:,}")

optimizer = AdamW(filter(lambda p: p.requires_grad, lm.parameters()), lr=LR)

# Диагностика
print("Диагностика...")
desc0, wav0 = dataset[0]
with torch.no_grad():
    wav0_t = wav0.unsqueeze(0).to(DEVICE)
    enc0, _ = model.compression_model.encode(wav0_t)
    chunk0  = enc0[:, :, :MAX_TOKENS + 1]
    attr0, _ = model._prepare_tokens_and_attributes([desc0], None)
    tok0  = lm.condition_provider.tokenize(attr0)
    cond0 = lm.condition_provider(tok0)
    out0  = lm.compute_predictions(chunk0, [], cond0)

nan_count  = torch.isnan(out0.logits).sum().item()
total_vals = out0.logits.numel()
mask_valid = out0.mask.sum().item()
print(f"[DEBUG] logits NaN: {nan_count}/{total_vals} (intentional delay-pattern NaNs)")
print(f"[DEBUG] mask valid positions: {mask_valid}/{out0.mask.numel()}")

# Проверяем loss с nan_to_num
logits_s = out0.logits[:, :, :-1, :]
targets_s = chunk0[:, :, 1:].long().clamp(0, lm.card - 1)
mask_s    = out0.mask[:, :, :-1]
B, K, t, card = logits_s.shape
lf = logits_s.reshape(B * K * t, card).nan_to_num(0.0)  # <-- ключевое исправление
tf = targets_s.reshape(B * K * t)
mf = mask_s.reshape(B * K * t).float()
test_loss = (F.cross_entropy(lf, tf, reduction='none') * mf).sum() / mf.sum().clamp(min=1)
print(f"[DEBUG] test loss: {test_loss.item():.4f}  (должно быть число, не NaN)")

lm.train()

for epoch in range(EPOCHS):
    total_loss  = 0.0
    valid_steps = 0

    for description, waveform in dataset:
        optimizer.zero_grad()
        wav_tensor = waveform.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            encoded, _ = model.compression_model.encode(wav_tensor)

        T = encoded.shape[2]
        chunk_losses = []

        for start in range(0, T - 1, MAX_TOKENS):
            end = min(start + MAX_TOKENS + 1, T)
            if end - start < 2:
                continue
            chunk = encoded[:, :, start:end]

            attributes, _ = model._prepare_tokens_and_attributes([description], None)
            with torch.no_grad():
                tokenized = lm.condition_provider.tokenize(attributes)
                condition_tensors = lm.condition_provider(tokenized)

            out = lm.compute_predictions(chunk, [], condition_tensors)

            logits_shifted = out.logits[:, :, :-1, :]
            targets        = chunk[:, :, 1:].long().clamp(0, lm.card - 1)
            mask_shifted   = out.mask[:, :, :-1]

            B, K, t, card = logits_shifted.shape
            # nan_to_num: заменяем намеренные NaN (delay pattern) нулями
            logits_flat  = logits_shifted.reshape(B * K * t, card).nan_to_num(0.0)
            targets_flat = targets.reshape(B * K * t)
            mask_flat    = mask_shifted.reshape(B * K * t).float()

            n_valid = mask_flat.sum()
            if n_valid == 0:
                continue

            loss = (F.cross_entropy(logits_flat, targets_flat, reduction='none') * mask_flat).sum() / n_valid

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  [WARN] неожиданный NaN/Inf, start={start}")
                continue

            chunk_losses.append(loss)

        if not chunk_losses:
            continue

        track_loss = torch.stack(chunk_losses).mean()
        track_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            filter(lambda p: p.requires_grad, lm.parameters()), max_norm=1.0
        )
        optimizer.step()

        total_loss  += track_loss.item()
        valid_steps += 1

    if valid_steps > 0:
        print(f"Epoch {epoch+1}/{EPOCHS} — loss: {total_loss / valid_steps:.4f}")
    else:
        print(f"Epoch {epoch+1}/{EPOCHS} — нет валидных шагов!")

ckpt_path = os.path.join(OUTPUT_DIR, "musicgen-finetuned.pt")
torch.save(lm.state_dict(), ckpt_path)
print(f"Чекпоинт сохранён: {ckpt_path}")
