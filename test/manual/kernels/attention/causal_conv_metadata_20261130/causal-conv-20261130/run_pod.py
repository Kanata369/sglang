"""Bounded RunPod experiment controller; always terminates its own Pod."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(os.environ.get("CONV_LAB_ROOT", str(Path(__file__).resolve().parent))).resolve()
NAME = os.environ.get("CONV_LAB_NAME", "sglang-conv-scout-20261130")


def cli(*args, timeout=60):
    result = subprocess.run(["runpodctl", *args], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"runpodctl {args[:2]}: {result.stderr[:1000]}")
    return json.loads(result.stdout)


def log(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), message, flush=True)


def terminate(pod_id):
    for attempt in range(4):
        try:
            cli("pod", "delete", pod_id)
            log(f"Terminated Pod {pod_id}")
            return True
        except Exception as exc:
            log(f"Termination attempt {attempt + 1}: {exc}")
            try:
                if not any(p["id"] == pod_id for p in cli("pod", "list")):
                    return True
            except Exception:
                pass
            time.sleep(5)
    try:
        cli("pod", "stop", pod_id)
        log(f"Stopped Pod {pod_id}; disk deletion needs retry")
    except Exception as exc:
        log(f"STOP FAILED {pod_id}: {exc}")
    return False


def guard(pod_id):
    deadline = time.monotonic() + 5400
    while time.monotonic() < deadline:
        if (ROOT / "cleanup.json").exists():
            return
        time.sleep(30)
    terminate(pod_id)


def main():
    pod_id = None
    start = time.monotonic()
    plan = json.loads((ROOT / "plan.json").read_text()) if (ROOT / "plan.json").exists() else {}
    try:
        before = cli("user")
        if not (ROOT / "account-before.json").exists():
            (ROOT / "account-before.json").write_text(json.dumps({k: before[k] for k in ["clientBalance", "currentSpendPerHr"]}, indent=2))
        existing = [p for p in cli("pod", "list") if p.get("name") == NAME]
        if existing:
            recorded = json.loads((ROOT / "pod.json").read_text())
            if len(existing) != 1 or recorded["id"] != existing[0]["id"]:
                raise RuntimeError("Existing Pod does not match this experiment's ownership record")
            pod = recorded
            pod_id = recorded["id"]
            gpu = "existing experiment Pod"
        for gpu in ([] if pod_id else ["NVIDIA GeForce RTX 4090", "NVIDIA A40"]):
            try:
                extras = []
                if plan.get("docker_args"):
                    extras += ["--docker-args", plan["docker_args"]]
                if plan.get("min_cuda"):
                    extras += ["--min-cuda-version", plan["min_cuda"]]
                pod = cli("pod", "create", "--name", NAME, "--gpu-id", gpu,
                          "--cloud-type", "SECURE", "--gpu-count", "1",
                          "--image", plan.get("image", "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"),
                          "--container-disk-in-gb", str(plan.get("disk_gb", 30)), "--volume-in-gb", "0",
                          "--ports", "22/tcp", *extras, timeout=150)
                pod_id = pod["id"]
                break
            except Exception as exc:
                log(f"Creation for {gpu}: {exc}")
                matches = [p for p in cli("pod", "list") if p.get("name") == NAME]
                if matches:
                    pod = matches[0]
                    pod_id = pod["id"]
                    break
        if pod_id is None:
            raise RuntimeError("No requested GPU was available")
        (ROOT / "pod.json").write_text(json.dumps(pod, indent=2))
        log(f"Created {pod_id}, GPU {gpu}")
        guard_log = open(ROOT / "guard.log", "a")
        subprocess.Popen(["caffeinate", "-i", sys.executable, "-I", str(Path(__file__).resolve()), "--guard", pod_id],
                         stdout=guard_log, stderr=subprocess.STDOUT, start_new_session=True)
        rate = pod.get("costPerHr", pod.get("costPerHour"))
        if rate is not None and float(rate) > 1.1:
            raise RuntimeError(f"Unexpected hourly rate: {rate}")
        ssh = None
        while time.monotonic() - start < plan.get("readiness_seconds", 600):
            detail = cli("pod", "get", pod_id)
            (ROOT / "pod-latest.json").write_text(json.dumps(detail, indent=2))
            runtime = detail.get("runtime") or {}
            ports = runtime.get("ports") or []
            direct = next((p for p in ports if p.get("privatePort") == 22 and p.get("isIpPublic")), None)
            if detail.get("ssh") and detail["ssh"].get("ip"):
                host, port = detail["ssh"]["ip"], detail["ssh"]["port"]
            elif direct:
                host, port = direct["ip"], direct["publicPort"]
            elif detail.get("publicIp") and (detail.get("portMappings") or {}).get("22"):
                host, port = detail["publicIp"], detail["portMappings"]["22"]
            else:
                time.sleep(10)
                continue
            ssh = ["ssh", "-i", str(Path.home() / ".ssh/id_ed25519"), "-p", str(port),
                   "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                   "-o", f"UserKnownHostsFile={ROOT / 'known_hosts'}", "-o", "ConnectTimeout=10",
                   "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3", f"root@{host}"]
            probe = subprocess.run([*ssh, "true"], capture_output=True, text=True, timeout=20)
            if probe.returncode == 0:
                break
            log("SSH not ready: " + probe.stderr[-250:])
            ssh = None
            time.sleep(10)
        if ssh is None:
            raise RuntimeError("SSH readiness deadline exceeded")
        (ROOT / "connection.json").write_text(json.dumps({"host": host, "port": port, "pod_id": pod_id}))
        log("SSH ready")
        subprocess.run([*ssh, "mkdir -p /root/conv-lab/results /root/conv-lab/source"], check=True, timeout=30)
        payload = plan.get("payload", ["experiment.py", "remote_watchdog.py"])
        payload += [name for name in ["baseline.py", "prototype.py"] if (ROOT / name).exists()]
        for filename in payload:
            with open(ROOT / filename, "rb") as stream:
                subprocess.run([*ssh, f"tee /root/conv-lab/{filename} >/dev/null"], stdin=stream, check=True, timeout=40)
        subprocess.run([*ssh, "nohup python -u /root/conv-lab/remote_watchdog.py >/root/conv-lab/watchdog.log 2>&1 </dev/null &"], check=True, timeout=30)
        log("Remote 70-minute self-stop watchdog installed")
        remote_python = plan.get("python", "python")
        experiment_seconds = int(plan.get("experiment_seconds", 2700))
        command = f"cd /root/conv-lab && timeout --signal=TERM --kill-after=30s {experiment_seconds}s {remote_python} -u experiment.py >results/run.log 2>&1; code=$?; printf '%s' \"$code\" >results/exit-code; exit $code"
        run = subprocess.run([*ssh, command], timeout=experiment_seconds + 150)
        log(f"Remote experiment returned {run.returncode}")
        with open(ROOT / "results.tar.gz", "wb") as stream:
            subprocess.run([*ssh, "tar -C /root/conv-lab -czf - results source watchdog.log"], stdout=stream, check=True, timeout=90)
        log("Results downloaded")
        (ROOT / "run-status.json").write_text(json.dumps({"remote_returncode": run.returncode, "elapsed_seconds": time.monotonic() - start}))
    except Exception as exc:
        log(f"EXPERIMENT ERROR: {type(exc).__name__}: {exc}")
        (ROOT / "controller-error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        # Keep any partial remote evidence before cleanup when reachable.
        if "ssh" in locals() and ssh:
            try:
                with open(ROOT / "partial-results.tar.gz", "wb") as stream:
                    subprocess.run([*ssh, "tar -C /root/conv-lab -czf - results source watchdog.log"], stdout=stream, timeout=45)
            except Exception:
                pass
    finally:
        if pod_id is not None:
            deleted = terminate(pod_id)
            (ROOT / "cleanup.json").write_text(json.dumps({"pod_id": pod_id, "deleted": deleted, "elapsed_seconds": time.monotonic() - start}, indent=2))
        try:
            after = cli("user")
            (ROOT / "account-after.json").write_text(json.dumps({k: after[k] for k in ["clientBalance", "currentSpendPerHr"]}, indent=2))
            log(f"Final spend/hour: {after['currentSpendPerHr']}; balance: {after['clientBalance']}")
        except Exception as exc:
            log(str(exc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard")
    args = parser.parse_args()
    if args.guard:
        guard(args.guard)
    else:
        main()
