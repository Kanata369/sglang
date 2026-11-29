"""Best-effort remote self-stop using only RunPod's built-in scoped key."""
import json
import os
import time
import urllib.request

pod_id = os.environ.get("RUNPOD_POD_ID")
key = os.environ.get("RUNPOD_API_KEY")
if not pod_id or not key:
    print("Built-in Pod-scoped credential unavailable; independent local watchdog remains active", flush=True)
    raise SystemExit(0)
url = f"https://rest.runpod.io/v1/pods/{pod_id}"
headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
try:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as response:
        print(f"Scoped GET capability: HTTP {response.status}", flush=True)
except Exception as exc:
    print(f"Scoped GET capability unavailable: {type(exc).__name__}; self-stop permission unverified", flush=True)
time.sleep(4200)
for attempt in range(4):
    try:
        request = urllib.request.Request(url + "/stop", data=b"{}", headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=20) as response:
            print(f"Self-stop HTTP {response.status}", flush=True)
        break
    except Exception as exc:
        print(f"Self-stop attempt {attempt + 1}: {type(exc).__name__}", flush=True)
        time.sleep(15)
