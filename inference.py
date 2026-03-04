import argparse
import pandas as pd
import torch
import matplotlib.pyplot as plt
from model import TimeSeriesTransformer


def load_series(csv_path: str):
    df = pd.read_csv(csv_path)
    return df["value"].values.astype("float32")


def predict(model, series, seq_len: int, horizon: int = 50):
    model.eval()
    preds = []
    input_seq = torch.tensor(series[:seq_len]).unsqueeze(0).unsqueeze(-1)
    with torch.no_grad():
        for _ in range(horizon):
            out = model(input_seq.to(next(model.parameters()).device))
            preds.append(out.item())

            input_seq = torch.cat([input_seq[:, 1:, :],
                                   out.view(1, 1, 1)], dim=1)
    return preds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.csv")
    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=200)
    args = parser.parse_args()

    series = load_series(args.data)

    model = TimeSeriesTransformer()
    model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
    model.to("cpu")

    forecast = predict(model, series, args.seq_len, args.horizon)

    plt.figure(figsize=(10, 5))
    plt.plot(series, label="historical")
    plt.plot(range(len(series), len(series) + len(forecast)),
             forecast, label="forecast", linestyle="--")
    plt.xlabel("time step")
    plt.ylabel("value")
    plt.title("Time Series Forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig("forecast.png")