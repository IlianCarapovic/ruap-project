# RUAP projekt: predviđanje vremena za sutra

Modeli: temperatura (regresija), kiša (klasifikacija), maksimalna brzina vjetra (regresija).

## Pokretanje

    python -m venv .venv
    # Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python -m src.fetch

## Podaci

Weather data by [Open-Meteo.com](https://open-meteo.com/), licenca CC BY 4.0.
