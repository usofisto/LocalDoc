# LocalDoc — `llama.cpp` + C++ чанкер негизиндеги офлайн RAG-ассистент

[English](README.md) | [Русский](README.ru.md) | [Кыргызча](README.ky.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**100% офлайн PDF документтер боюнча AI-ассистент**: жоопторду так **бет номерине шилтеме** менен берет, **C++ UTF-8 чанкери**, **FAISS** вектордук издөөсү жана 4 ГБ VRAM видеокартада (`GTX 1050 Ti`) **Ternary-Bonsai-2-9B (1-бит `PTQ1_0`, 1.9 ГБ)** моделинин **кванттоо бенчмаркы** бар.

---

## Кайсы көйгөйдү чечет
Кызматкерлер узун PDF документтерден (келишимдер, банк тарифтери, эрежелер) жооп издөөгө бир нече саат коротушат, ал эми купуя документтерди булуттагы LLM серверлерине жөнөтүүгө тыюу салынган. **LocalDoc** толугу менен локалдык компьютерде иштейт, секунданын ичинде жооп берет жана дайыма `[файл_аты, X-бет]` көрсөтөт.

---

## Архитектура

```mermaid
flowchart LR
    A["PDF Документтер"] --> B["PyMuPDF Бет окугуч"]
    B --> C["C++ UTF-8 Чанкер (libchunker.so)"]
    C --> D["multilingual-e5-small + FAISS"]
    D --> E["llama.cpp Server (Bonsai-9B PTQ1_0)"]
    E --> F["Gradio UI + Бет шилтемелери"]
```

---

## Технологиялык стек
- **Локалдык инференс:** `llama.cpp` (`llama-server` Vulkan flash-attention менен)
- **Сыналган моделдер:**
  - `Ternary-Bonsai-2-9B-PTQ1_0` (1.9 ГБ, 1-биттүү тернардык)
  - `Ternary-Bonsai-2-2B-Q2_0` (521 МБ, 2-биттүү)
  - `Ternary-Bonsai-2-2B-PTQ1_0` (409 МБ, 1-биттүү тернардык)
- **Өздүк C++ модулу:** [`cpp/chunker.cpp`](cpp/chunker.cpp) — сөз чектерин сактап бөлүүчү UTF-8 чанкер, `libchunker.so` катары компиляцияланып Python-го `ctypes` аркылуу туташтырылган.
- **Эмбеддингдер жана вектордук база:** `intfloat/multilingual-e5-small` + `FAISS` (`IndexFlatIP`)
- **Интерфейс:** `Gradio`

---

## Тез баштоо

```bash
# 1. C++ чанкерди компиляциялоо
g++ -O3 -Wall -Wextra -shared -fPIC cpp/chunker.cpp -o cpp/libchunker.so

# 2. Python китепканаларын орнотуу
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Тесттик PDF файлдарын түзүү (же data/ папкасына өз PDF'териңизди салыңыз)
python scripts/create_sample_pdfs.py

# 4. Gradio интерфейсин иштетүү (керек болсо модель менен llama-server өзү жүктөлөт)
python app.py
```

> **Биринчи иштетүүдө автоматтык жөндөө:**
> - Эгер `models/` папкасында `.gguf` модель жок болсо, **LocalDoc** HuggingFace'тен `Qwen/Qwen2.5-3B-Instruct-GGUF` (`qwen2.5-3b-instruct-q4_k_m.gguf`) моделин өзү жүктөп алат.
> - Эгер `llama-server` системада (`PATH` же `LOCALDOC_SERVER_BIN`) табылбаса, `ggml-org/llama.cpp` расмий релиздеринен `bin/` папкасына автоматтык түрдө жүктөлөт.
> - Каалаган моделди же бинарникти `LOCALDOC_MODEL_PATH`, `LOCALDOC_HF_REPO`, `LOCALDOC_HF_FILE` жана `LOCALDOC_SERVER_BIN` аркылуу өзгөртүүгө болот.

---

## Кванттоо бенчмаркы (GTX 1050 Ti, 4 ГБ VRAM)

**10 бирдей RAG-суроодо** текшерилди (C++ чанкинг `~0.1–0.3 мс`, FAISS издөө `35–83 мс`):

| Модель жана кванттоо | GGUF көлөмү | Орточо ылдамдык | Пик VRAM | Сервер RAM | Жооп сапаты |
|---|---:|---:|---:|---:|---|
| `Bonsai-2-2B (PTQ1_0)` | 409 МБ | 54.7 tok/s | 615 MB | 1,259 MB | Жакшы (майда сандарды өткөрүп жибериши мүмкүн) |
| `Bonsai-2-2B (Q2_0)` | 521 МБ | **71.2 tok/s** | 716 MB | 1,297 MB | Жакшы (эң тез ~2.0 сек) |
| `Bonsai-2-9B (PTQ1_0)` | 1,905 МБ | 17.2 tok/s | 2,220 MB | 1,789 MB | **Эң мыкты** (так сандар жана шилтемелер) |

![Quantization Benchmark](benchmarks/quantization_benchmark.png)

Бенчмаркты кайра иштетүү:
```bash
python benchmarks/run_benchmark.py
```

---

## Лицензия

Бул долбоор [MIT License](LICENSE) лицензиясы астында таратылат.
