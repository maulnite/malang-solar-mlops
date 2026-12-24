---
title: Malang Solar Forecast
emoji: ☀️
colorFrom: yellow
colorTo: blue
sdk: static
app_file: index.html
pinned: false
short_description: Corrected solar radiation forecast for Malang, Indonesia
---

Fetches the latest ECMWF IFS run through the Open-Meteo Single Runs API and corrects its solar radiation forecast, up to 24 hours after the run started, with the model trained by [malang-solar-mlops](https://github.com/maulnite/malang-solar-mlops). The random forest runs in the visitor's browser, so there is no server to keep awake.

| File | Content |
|---|---|
| `forecast.js` | Download, features and random forest inference |
| `app.js`, `index.html` | The page |
| `scorecard.js` | Text for the daily scorecard, which `.github/workflows/scorecard.yml` writes to the `scorecard` branch |
| `model.bin.gz`, `model_info.json` | The pipeline's `@staging` model and its validation metrics, written by `tools/export_demo_model.py`. The model file is not stored in Git. |

To update the demo after retraining, export the model again and upload this folder to the Space.

Run locally:

```bash
python -m http.server 7860 --directory demo
```

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Academic project, not an operational forecast.
