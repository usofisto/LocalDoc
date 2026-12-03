# LocalDoc — Офлайн RAG-ассистент на `llama.cpp` + C++ чанкер

[English](README.md) | [Русский](README.ru.md) | [Кыргызча](README.ky.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Полностью офлайн AI-ассистент по документам (PDF)** с указанием точных страниц-источников, собственным **UTF-8 чанкером на C++**, векторным поиском **FAISS** и **бенчмарком квантизации** на базе **Ternary-Bonsai-2-9B (1-бит `PTQ1_0`, 1.9 ГБ)** на видеокарте с 4 ГБ VRAM (`GTX 1050 Ti`).

---

## Какую проблему решает
Сотрудники тратят часы на поиск ответов в длинных PDF (договоры, банковские тарифы, регламенты), а отправлять конфиденциальные документы в облачные LLM нельзя. **LocalDoc** работает на 100% локально, отвечает за секунды и всегда показывает `[имя_файла, стр. X]`.

---

## Архитектура

```mermaid
flowchart LR
    A["PDF Документы"] --> B["PyMuPDF Парсер страниц"]
    B --> C["C++ UTF-8 Чанкер (libchunker.so)"]
    C --> D["multilingual-e5-small + FAISS"]
    D --> E["llama.cpp Server (Bonsai-9B PTQ1_0)"]
    E --> F["Gradio UI + Ссылки на страницы"]
```

---

## Стек технологий
- **Локальный инференс:** `llama.cpp` (`llama-server` с Vulkan flash-attention)
- **Протестированные модели:**
  - `Ternary-Bonsai-2-9B-PTQ1_0` (1.9 ГБ, 1-битная тернарная)
  - `Ternary-Bonsai-2-2B-Q2_0` (521 МБ, 2-битная)
  - `Ternary-Bonsai-2-2B-PTQ1_0` (409 МБ, 1-битная тернарная)
- **Свой модуль на C++:** [`cpp/chunker.cpp`](cpp/chunker.cpp) — UTF-8 чанкер с перекрытием и выравниванием по границам слов, скомпилированный в `libchunker.so` и подключённый к Python через `ctypes`.
- **Эмбеддинги и векторная база:** `intfloat/multilingual-e5-small` + `FAISS` (`IndexFlatIP`)
- **Интерфейс:** `Gradio`

---

## Быстрый старт

```bash
# 1. Скомпилировать C++ чанкер
g++ -O3 -Wall -Wextra -shared -fPIC cpp/chunker.cpp -o cpp/libchunker.so

# 2. Установить Python-зависимости
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Сгенерировать тестовые PDF (или положить свои PDF в data/)
python scripts/create_sample_pdfs.py

# 4. Запустить интерфейс Gradio (автоматически скачает модель и llama-server при необходимости)
python app.py
```

> **Автоматическая настройка при первом запуске:**
> - Если в `models/` нет `.gguf` модели, **LocalDoc** сам скачает `Qwen/Qwen2.5-3B-Instruct-GGUF` (`qwen2.5-3b-instruct-q4_k_m.gguf`) с HuggingFace.
> - Если `llama-server` не найден в `PATH` или `LOCALDOC_SERVER_BIN`, он автоматически скачается из официальных релизов `ggml-org/llama.cpp` в `bin/`.
> - Любую модель или бинарник можно задать вручную через `LOCALDOC_MODEL_PATH`, `LOCALDOC_HF_REPO`, `LOCALDOC_HF_FILE` и `LOCALDOC_SERVER_BIN`.

---

## Бенчмарк квантизации (GTX 1050 Ti, 4 ГБ VRAM)

Замер на **10 одинаковых RAG-вопросах** (C++ чанкинг `~0.1–0.3 мс`, поиск в FAISS `35–83 мс`):

| Модель и квантизация | Размер GGUF | Средняя скорость | Пик VRAM | RAM сервера | Качество ответов |
|---|---:|---:|---:|---:|---|
| `Bonsai-2-2B (PTQ1_0)` | 409 МБ | 54.7 tok/s | 615 MB | 1,259 MB | Хорошо (упускает мелкие детали) |
| `Bonsai-2-2B (Q2_0)` | 521 МБ | **71.2 tok/s** | 716 MB | 1,297 MB | Хорошо (самый быстрый ~2.0 с) |
| `Bonsai-2-9B (PTQ1_0)` | 1,905 МБ | 17.2 tok/s | 2,220 MB | 1,789 MB | **Лучшее** (точные цифры и ссылки) |

![Quantization Benchmark](benchmarks/quantization_benchmark.png)

Повторный запуск бенчмарка:
```bash
python benchmarks/run_benchmark.py
```

---

## Лицензия

Проект распространяется под лицензией [MIT License](LICENSE).
