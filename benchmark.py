import time
import httpx
import asyncio
import numpy as np
import pandas as pd

API_URL = "http://localhost:8000/api/v1/sentiment"
PAYLOAD = {"text": "Production load testing on asynchronous FastAPI pipelines."}
NUM_REQUESTS = 50

async def send_req(client):
    t0 = time.perf_counter()
    resp = await client.post(API_URL, json=PAYLOAD)
    lat = (time.perf_counter() - t0) * 1000
    return lat, resp.status_code

async def run_benchmark():
    print(f"Executing concurrency load test ({NUM_REQUESTS} requests)...")
    async with httpx.AsyncClient(timeout=30.0) as client:
        tasks = [send_req(client) for _ in range(NUM_REQUESTS)]
        results = await asyncio.gather(*tasks)

    latencies = [r[0] for r in results if r[1] == 200]
    p50 = np.percentile(latencies, 50)
    p90 = np.percentile(latencies, 90)
    p99 = np.percentile(latencies, 99)
    throughput = len(latencies) / (sum(latencies) / 1000)

    metrics = pd.DataFrame([{
        "Endpoint": "/api/v1/sentiment",
        "Total Requests": NUM_REQUESTS,
        "P50 Latency (ms)": round(p50, 2),
        "P90 Latency (ms)": round(p90, 2),
        "P99 Latency (ms)": round(p99, 2),
        "Throughput (req/s)": round(throughput, 2)
    }])

    print("\n--- Empirical Latency Benchmark ---")
    print(metrics.to_string(index=False))
    metrics.to_csv("benchmark_metrics.csv", index=False)
    print("\nSaved report to 'benchmark_metrics.csv'!")

if __name__ == "__main__":
    asyncio.run(run_benchmark())