# Анализ временного ряда

В данной работе используется модель на основе архитектуры Transformer, которая предсказывает следующие значения временного ряда.

## Как запустить:
```bash
git clone https://github.com/daniel-markin/Time-Series-Analysis.git && cd Time-Series-Analysis && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python generate_data.py && python train.py && python inference.py
```

## График MSE (Mean Squared Error):
![](mse.png)

## Временной ряд:
![](forecast.png)
