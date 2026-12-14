# IUM – pipeline ML z CI

![CI](https://github.com/irintinuviel/ium-lab05/actions/workflows/ci.yml/badge.svg)

Pipeline klasyfikacji win (zbiór Wine, scikit-learn) z laboratoriów 3–8
z przedmiotu Inżynieria uczenia maszynowego.

## Etapy

1. `src/data_prep.py` – przygotowanie danych
2. `src/train.py` – trening modelu
3. `src/evaluate.py` – ewaluacja i zapis metryk

## Uruchomienie

```bash
docker compose up --build      # trening + panel z wynikami na http://localhost:8080
pytest -v                      # testy jednostkowe
ruff format --check . && ruff check .   # formatowanie i lint
```

## CI

- GitHub Actions: `.github/workflows/ci.yml`
- Jenkins: `Jenkinsfile` (Checkout → Build → Lint → Test → Train, archiwizacja `model.pkl`)
