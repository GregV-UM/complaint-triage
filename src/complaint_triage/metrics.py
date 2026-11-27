from prometheus_client import Counter, Histogram

#same names as the Session 4 shop model, so the provided Grafana dashboard works unchanged
PREDICTIONS = Counter("predictions", "Number of complaints routed")
LATENCY = Histogram("prediction_latency_seconds", "Time taken to answer a routing request")
INPUTS = Histogram(
    "prediction_input",
    "Input values received (here: narrative length in characters)",
    buckets=[100, 250, 500, 750, 1000, 1500, 2000, 3000, 5000, 8000, 15000],
)
