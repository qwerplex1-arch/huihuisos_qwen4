# Qwen4-35B-A3B Turbo Stack (AMD RX 7600 8GB + R7 5700X)

Локальный гибридный стек для **Qwen4-35B-A3B (`UD-IQ3_XXS`)** поверх `PolyStrata` (`strata-poly.exe 0.1.66`, HIP RDNA3 `gfx1102`) + нативный CPU vision encoder (`strata-vision.exe`, 0 МБ VRAM).

## Результаты на RX 7600 (8 ГБ VRAM) + Ryzen 7 5700X + 32 ГБ DDR4-3200
| Пресет | Средняя | Python A* (RU) | Логика/математика (RU) | Async Python (EN) | VRAM слоты | VRAM Hit |
|---|---:|---:|---:|---:|---:|---:|
| Старый `TURBO` | `56.04 tok/s` | `68.7 tok/s` | `47.8 tok/s` | `51.6 tok/s` | `1 860 / 10 496` | `85.0%` |
| Новый **`NITRO`** | **`72.53 tok/s`** | **`88.1 tok/s`** | **`65.7 tok/s`** | **`63.7 tok/s`** | **`2 659 / 10 496`** | **`91.5–95.7%`** |

## Что внутри
- `server.py` — OpenAI-совместимый FastAPI сервер (`http://127.0.0.1:8080/v1`) + Web Studio.
- `engine_core.py` — супервизор `strata-poly.exe --serve` (`HIGH_PRIORITY_CLASS` + `winmm.timeBeginPeriod(1)`).
- `vision_encoder.py` — ленивый CPU AVX2 энкодер `strata-vision.exe` (0 МБ VRAM, LRU-кэш `.sve`).
- `tokenizer_wrap.py` — обёртка токенизатора Qwen4 с поддержкой `<|image_pad|>`.
- `presets.json` — пресеты `NITRO` (по умолчанию), `TURBO` и `LOSSLESS`.
- `static/index.html` — Web Studio с переключением пресетов и живыми метриками.
- `profiles/qwen4-rx7600.prof` — профиль использования экспертов.
- `START_QWEN4_TURBO.bat` — запуск одной кнопкой.
- `NOTES_RX7600_OPTIMIZATION.txt` — подробный журнал всех тестов, замеров и фиксов.

## Ключевые оптимизации (`NITRO`)
- `--max-vram-mib 6500` + `STRATA_WDDM_MARGIN_MIB=256` (0 WDDM pressure-сбросов)
- `--dense-requant q4_0` + `--snap-dtype bf16` + `--draft-head-q4` + `--no-grammar` → **+799 горячих экспертов в VRAM**
- `--defer-rank 2` — асинхронное перекрытие CPU-экспертов со следующим слоем GPU
- `--route-top 5 --cache-bias 1.1 --skip-weight 0.06 --tail-renorm`
- `--threads 8` + `STRATA_POLY_CPU_SPIN_US=1000`
