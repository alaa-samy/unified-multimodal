"""
Measure REAL runtime performance for thesis Table 5.

Run from the backend folder:
    pip install psutil requests
    python scripts/measure_runtime_stats.py

The script STARTS the server itself (uvicorn main:app, port 8000), then
measures:
  - idle memory (server up, models NOT yet loaded)
  - first-request latency (cold: data + model lazy-load happens here)
  - warm-request latency (average of 3 searches)
  - active memory after the model is loaded

Do NOT have another instance of the backend running on port 8000.
Stop the script with Ctrl+C if needed - it terminates the server at exit.
"""
import subprocess
import sys
import time

import psutil
import requests

BASE = "http://127.0.0.1:8000"


def wait_ready(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            # /docs is FastAPI's built-in docs page - always exists
            requests.get(BASE + "/docs", timeout=2)
            return time.time() - t0
        except Exception:
            time.sleep(0.5)
    raise SystemExit("Server did not start within 120s - check main.py runs on its own")


def timed_search():
    t = time.time()
    r = requests.post(BASE + "/search/intelligent",
                      data={"text": "blue chair"}, timeout=600)
    r.raise_for_status()
    return (time.time() - t) * 1000.0


def main():
    print("Starting server (uvicorn main:app, port 8000)...")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", "8000"])
    try:
        ready = wait_ready()
        p = psutil.Process(proc.pid)
        rss_idle_mb = p.memory_info().rss / 1e6
        print(f"Server ready in {ready:.1f}s | idle RSS: {rss_idle_mb:.0f} MB (no models loaded)")

        print("Sending FIRST search (cold start - lazy loading happens now)...")
        cold_ms = timed_search()
        rss_active_mb = p.memory_info().rss / 1e6
        print(f"Cold request: {cold_ms:.0f} ms | RSS after load: {rss_active_mb:.0f} MB")

        warm = [timed_search() for _ in range(3)]
        print(f"Warm requests: {[f'{w:.0f}' for w in warm]} ms "
              f"(avg {sum(warm)/len(warm):.0f} ms)")

        print("\n" + "=" * 64)
        print("PASTE-READY TABLE 5 (measured on your machine, CPU+GPU as configured)")
        print("=" * 64)
        print(f"""
Metric                       Value
---------------------------------------------------------------
Server startup (API ready)   {ready:6.1f} s
Cold start (first request)   {cold_ms/1000:6.1f} s   (data + model lazy-load)
Warm request (avg of 3)      {sum(warm)/len(warm):6.0f} ms  (model in memory)
Memory idle (no models)      {rss_idle_mb:6.0f} MB
Memory active (models in)    {rss_active_mb:6.0f} MB
---------------------------------------------------------------
Note: cold-start figure includes the ~30s one-time model load that
main.py performs lazily on the first request (see [CLIP] Loading log).
""")
        print("Optional Modal deployment config (from modal_app.py, real values):")
        print("  memory=2048 MB, timeout=600 s, min_containers=0, max_containers=3,")
        print("  scaledown_window=60 s, up to 100 concurrent requests per container")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
