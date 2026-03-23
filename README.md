# 🎵 MusicGen API

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](https://docker.com)
[![CUDA](https://img.shields.io/badge/CUDA-11.8+-green.svg)](https://developer.nvidia.com/cuda-toolkit)

REST API для генерации музыки на основе текстового описания. Построен на **FastAPI + Celery + PostgreSQL + Redis**, модель — **Facebook MusicGen**. Поддерживает локальный GPU и опционально RunPod GPU-ферму.

---

## 📋 Содержание

- [Архитектура](#-архитектура)
- [Структура проекта](#-структура-проекта)
- [Быстрый старт](#-быстрый-старт)
- [API Endpoints](#-api-endpoints)
- [Примеры использования](#-примеры-использования)
- [Quality Presets](#-quality-presets)
- [Fine-tuning](#-fine-tuning)
- [Troubleshooting](#-troubleshooting)
- [Стек технологий](#-стек-технологий)

---

## 🏗 Архитектура

```
┌─────────────┐ POST /tracks/generate ┌─────────────┐
│   Клиент    │ ──────────────────────▶│   FastAPI   │
│  (curl/UI)  │ ◀───────── job_id ─────│   :8000     │
└─────────────┘                        └──────┬──────┘
                                              │ enqueue
                                         ┌────▼────┐
                                         │  Redis  │
                                         │ (broker)│
                                         └────┬────┘
                                              │ consume
                                         ┌────▼────┐
                                         │  Celery │
                                         │ Worker  │
                                         └────┬────┘
                                              │
                    ┌─────────────────────────┴─────────────────────────┐
                    │                                                   │
              ┌─────▼──────┐                                    ┌──────▼──────┐
              │ MusicGen   │                                    │   RunPod    │
              │ (local GPU)│                                    │ (опционал.) │
              └─────┬──────┘                                    └──────┬──────┘
                    │                                                   │
                    └─────────────────────────┬─────────────────────────┘
                                              │
                                         ┌────▼────┐
                                         │PostgreSQL│
                                         │ (jobs)   │
                                         └─────────┘
```

---

## 📁 Структура проекта

```
musicgen-api/
├── app/
│   ├── main.py              # FastAPI приложение, все эндпоинты
│   ├── config.py            # Настройки через pydantic-settings / .env
│   ├── auth.py              # Опциональная авторизация (Clerk JWT)
│   ├── db.py                # SQLAlchemy engine + сессия
│   ├── models.py            # ORM-модель TrackJob
│   ├── schemas.py           # Pydantic-схемы запросов и ответов
│   ├── musicgen_service.py  # Локальный инференс MusicGen
│   └── runpod_service.py    # Клиент RunPod API (опционально)
├── worker/
│   ├── celery_app.py        # Инициализация Celery
│   └── tasks.py             # Задача generate_track
├── dataset/
│   └── my_music/
│       └── train/
│           ├── track1.wav   # Аудио для дообучения
│           ├── track1.json  # {"description": "..."}
│           └── ...
├── checkpoints/
│   └── musicgen-finetuned.pt  # Дообученные веса LM
├── train.py                 # Fine-tuning скрипт
├── inference.py             # Быстрая проверка чекпоинта
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env
```

---

## ⚙️ Переменные окружения (.env)

```env
# Инфраструктура
DATABASE_URL=postgresql+psycopg://postgres:postgres@db:5432/musicgen
REDIS_URL=redis://redis:6379/0

# Пути
OUTPUT_DIR=./outputs
TEMP_DIR=./tmp

# Модель
DEFAULT_MODEL=facebook/musicgen-small
MAX_DURATION_SEC=30
DEFAULT_QUALITY=standard        # draft | standard | hifi

# Авторизация (необязательно)
ALLOW_ANONYMOUS=true
# CLERK_JWKS_URL=https://...
# CLERK_ISSUER=https://...

# RunPod (необязательно)
# RUNPOD_API_KEY=...
# RUNPOD_ENDPOINT_ID=...
```

---

## 🚀 Быстрый старт

### Требования

- Docker Desktop с поддержкой NVIDIA GPU
- NVIDIA Container Toolkit
- CUDA 11.8+

### 1. Клонировать и настроить

```bash
git clone https://github.com/your-username/musicgen-api
cd musicgen-api
cp .env.example .env
```

### 2. Запустить все сервисы

```bash
docker compose up --build
```

### Сервисы

| Сервис     | URL                         | Описание                    |
| ---------- | --------------------------- | --------------------------- |
| API        | http://localhost:8000       | FastAPI приложение          |
| Swagger UI | http://localhost:8000/docs  | Интерактивная документация  |
| ReDoc      | http://localhost:8000/redoc | Альтернативная документация |
| Flower     | http://localhost:5555       | Мониторинг Celery задач     |

> **Примечание:** Flower запускается отдельно:
> ```bash
> docker compose --profile monitoring up
> ```

---

## 📡 API Endpoints

### `GET /health`
Проверка состояния сервиса.

```json
{
  "status": "ok",
  "app": "musicgen-api",
  "gpu_available": true,
  "runpod_configured": false
}
```

---

### `POST /tracks/generate`
Создать задачу генерации. Возвращает `job_id` мгновенно.

**Тело запроса:**

```json
{
  "prompt": "lo-fi hip hop, mellow piano, soft drums, 80 bpm, relaxing",
  "duration_sec": 15,
  "quality": "standard",
  "model_name": "facebook/musicgen-small",
  "seed": 42,
  "use_gpu_farm": false
}
```

| Поле         | Тип    | По умолчанию | Описание                                |
| ------------ | ------ | ------------ | --------------------------------------- |
| `prompt`     | string | —            | Текстовое описание музыки               |
| `duration_sec` | int  | 10           | Длина трека (4–30 сек)                  |
| `quality`    | string | standard     | draft / standard / hifi                 |
| `model_name` | string | из .env      | Модель HuggingFace или путь к чекпоинту |
| `seed`       | int    | null         | Фиксированный сид для воспроизводимости |
| `use_gpu_farm` | bool | false        | Направить на RunPod (если настроен)     |

**Ответ (202 Accepted):**

```json
{
  "job_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "status": "queued",
  "backend": "local",
  "status_url": "/tracks/3fa85f64-5717-4562-b3fc-2c963f66afa6"
}
```

---

### `GET /tracks/{job_id}`
Проверить статус задачи.

| Статус    | Описание                  |
| --------- | ------------------------- |
| `queued`  | Ожидает в очереди Celery  |
| `running` | Модель генерирует         |
| `completed` | Готово, WAV доступен    |
| `failed`  | Ошибка, см. error_message |

---

### `GET /tracks/{job_id}/result`
Скачать готовый WAV-файл (32 kHz).

---

### `GET /tracks`
Список последних задач (по умолчанию 20).

---

## 💡 Примеры использования

### Bash

```bash
# 1. Создать задачу
JOB=$(curl -s -X POST http://localhost:8000/tracks/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"ambient electronic, synth pads, deep bass, 90 bpm","duration_sec":10}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")

echo "Job ID: $JOB"

# 2. Проверить статус
curl http://localhost:8000/tracks/$JOB

# 3. Скачать результат
curl -o result.wav http://localhost:8000/tracks/$JOB/result
```

### Python

```python
import requests
import time

API = "http://localhost:8000"

# Создать задачу
resp = requests.post(f"{API}/tracks/generate", json={
    "prompt": "dark techno, distorted kick, industrial, 140 bpm",
    "duration_sec": 15,
    "quality": "hifi"
})
job_id = resp.json()["job_id"]

# Ждать завершения
while True:
    status = requests.get(f"{API}/tracks/{job_id}").json()["status"]
    print(f"Status: {status}")
    if status == "completed":
        break
    if status == "failed":
        raise RuntimeError("Generation failed")
    time.sleep(3)

# Скачать
audio = requests.get(f"{API}/tracks/{job_id}/result").content
with open("output.wav", "wb") as f:
    f.write(audio)
print("Saved: output.wav")
```

---

## 🎚 Quality Presets

| Preset   | cfg_coef | top_k | Скорость      | Качество         |
| -------- | -------- | ----- | ------------- | ---------------- |
| draft    | 3.0      | 250   | ~2× быстрее   | Итерация идей    |
| standard | 5.0      | 250   | Базовый       | Сбалансированный |
| hifi     | 7.0      | 50    | ~2× медленнее | Максимальное     |

### Советы по промптам

- Указывай жанр, инструменты, темп (BPM), настроение
- `no vocals` / `with female vocals` — контроль вокала
- Для лучшего качества: `quality=hifi` + `model_name=facebook/musicgen-large`

---

## 🎯 Fine-tuning

Дообучение позволяет модели генерировать музыку в конкретном стиле.

### Подготовка датасета

```
dataset/my_music/train/
├── track1.wav
├── track1.json   → {"description": "dark ambient, slow, synth pads"}
├── track2.wav
├── track2.json   → {"description": "techno, 140 bpm, kick drum"}
└── ...
```

- **Минимум:** 3–5 треков (переобучение, только для теста)
- **Рекомендуется:** 20–50 треков
- **Формат:** WAV, любой sample rate (автоматически ресемплируется до 32 kHz)

### Запуск обучения

```bash
docker compose exec worker python train.py
```

**Параметры в `train.py`:**

| Параметр   | Значение | Описание |
| ---------- | -------- | -------- |
| `EPOCHS`   | 10       | Увеличь до 30–50 при большем датасете |
| `LR`       | 1e-5     | Уменьши до 5e-6 если loss перестаёт падать |
| `MAX_TOKENS` | 256    | Размер чанка (~5 сек), увеличь при большей VRAM |
| `MODEL_NAME` | `facebook/musicgen-small` | или medium/large |

### Ориентиры loss

| Loss     | Значение                       |
| -------- | ------------------------------ |
| ~7.6     | Старт (случайные предсказания) |
| ~3.5–4.0 | Модель изучила стиль           |
| ~2.0–2.5 | Хорошее качество               |
| < 1.5    | Риск переобучения              |

### Использование чекпоинта

Чекпоинт сохраняется в `./checkpoints/musicgen-finetuned.pt`.

Укажи путь в `.env` или в запросе:

```json
{
  "prompt": "my custom style",
  "model_name": "facebook/musicgen-small",
  "duration_sec": 10
}
```

---

## 🌐 Демо на Replit (через ngrok)

Replit не имеет GPU, но может служить публичным веб-фронтендом к твоему локальному API.

### 1. Открыть туннель на своём ПК

```bash
ngrok http 8000
# → Forwarding: https://xxxx.ngrok-free.app → localhost:8000
```

### 2. Создать Replit-демо (`demo.py`)

```python
import gradio as gr
import requests
import time

API_BASE = "https://xxxx.ngrok-free.app"  # твой ngrok URL

def generate(prompt, duration, quality):
    resp = requests.post(f"{API_BASE}/tracks/generate", json={
        "prompt": prompt,
        "duration_sec": int(duration),
        "quality": quality
    })
    if resp.status_code != 202:
        return None, f"Ошибка: {resp.text}"

    job_id = resp.json()["job_id"]

    for _ in range(60):
        time.sleep(3)
        status = requests.get(f"{API_BASE}/tracks/{job_id}").json()
        if status["status"] == "completed":
            audio = requests.get(f"{API_BASE}/tracks/{job_id}/result").content
            with open("/tmp/output.wav", "wb") as f:
                f.write(audio)
            return "/tmp/output.wav", "✅ Готово!"
        if status["status"] == "failed":
            return None, f"❌ Ошибка: {status.get('error_message')}"

    return None, "⏱ Таймаут"

demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Промпт", placeholder="lo-fi hip hop, piano, 80 bpm, relaxing"),
        gr.Slider(4, 30, value=10, step=1, label="Длительность (сек)"),
        gr.Radio(["draft", "standard", "hifi"], value="standard", label="Качество")
    ],
    outputs=[
        gr.Audio(label="Результат"),
        gr.Text(label="Статус")
    ],
    title="🎵 MusicGen Demo",
    description="Генерация музыки через текстовый промпт"
)

demo.launch()
```

**requirements.txt на Replit:**
```
gradio
requests
```

---

## 🔧 Troubleshooting

### CUDA out of memory
- Уменьши `MAX_TOKENS` в `train.py` до 128
- Используй `facebook/musicgen-small` вместо medium/large

### loss: nan при обучении
- Проверь что токены в диапазоне `0–2047` (`.clamp(0, lm.card - 1)`)
- Убедись что используется `.nan_to_num(0.0)` перед `cross_entropy`
- NaN в позициях delay-pattern — нормально, они маскируются через `out.mask`

### Worker не видит GPU
- Раскомментируй `deploy.resources` в `docker-compose.yml`
- Убедись что установлен NVIDIA Container Toolkit

### Celery задача зависла
- Открой Flower: http://localhost:5555
- Проверь логи: `docker compose logs worker`

---

## 🛠 Стек технологий

| Компонент       | Технология                     |
| --------------- | ------------------------------ |
| API фреймворк   | FastAPI 0.111                  |
| Очередь задач   | Celery 5 + Redis               |
| База данных     | PostgreSQL 16 + SQLAlchemy     |
| ML модель       | Facebook MusicGen (AudioCraft) |
| Контейнеризация | Docker + Docker Compose        |
| GPU             | NVIDIA CUDA 11.8+              |
| Python          | 3.11                           |

---

## 📝 License

MIT
