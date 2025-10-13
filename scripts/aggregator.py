#!/usr/bin/env python3
"""
Aggregator server with comprehensive metrics logging
"""
import time, json
import argparse
import threading
import psutil
from pathlib import Path
from flask import Flask, request, jsonify, send_file, abort
import torch

app = Flask(__name__)
lock = threading.Lock()

UPLOAD_DIR = Path("uploads")
AGG_PATH = Path("C:/Users/kaust/OneDrive/Desktop/AIDL2/aggregated.pth")
ALLOWED_EXT = {".pt", ".pth"}
CENTRAL_MODEL_PATH = Path("car_model_local.pth")
ROUND_FILE = Path("round.txt")


class AggregatorMetrics:
    def __init__(self):
        self.metrics_file = "aggregator_metrics.json"
        self.metrics = {
            "aggregation_events": [],
            "client_connections": [],
            "system_stats": [],
            "start_time": time.time(),
            "version": "v2_distributed"
        }

    def _save_metrics(self):
        with open(self.metrics_file, "w") as f:
            json.dump(self.metrics, f, indent=2)

    def log_aggregation(self, round_number, client_count, model_size_bytes, duration_sec, success=True, error_msg=""):
        entry = {
            "round": round_number,
            "timestamp": time.time(),
            "client_count": client_count,
            "model_size_mb": round(model_size_bytes / (1024 * 1024), 4),
            "duration_sec": round(duration_sec, 4),
            "throughput_mbps": round((model_size_bytes * 8 * client_count) / (duration_sec * 1_000_000), 4) if duration_sec > 0 else 0,
            "success": success,
            "error_msg": error_msg
        }
        self.metrics["aggregation_events"].append(entry)
        self._save_metrics()
        return entry

    def log_client_connection(self, node_id, action, file_size_bytes=None, success=True, error_msg=""):
        entry = {
            "node_id": node_id,
            "action": action,
            "timestamp": time.time(),
            "file_size_mb": round(file_size_bytes / (1024 * 1024), 4) if file_size_bytes else 0,
            "success": success,
            "error_msg": error_msg
        }
        self.metrics["client_connections"].append(entry)
        self._save_metrics()
        return entry

    def log_system_stats(self):
        entry = {
            "timestamp": time.time(),
            "cpu_percent": psutil.cpu_percent(interval=0.5),
            "memory_percent": psutil.virtual_memory().percent,
            "disk_usage_percent": psutil.disk_usage("/").percent,
            "net_io": psutil.net_io_counters()._asdict()
        }
        self.metrics["system_stats"].append(entry)
        self._save_metrics()
        return entry


metrics = AggregatorMetrics()


def ensure_dirs():
    UPLOAD_DIR.mkdir(exist_ok=True)
    AGG_PATH.parent.mkdir(exist_ok=True)
    if not ROUND_FILE.exists():
        ROUND_FILE.write_text("0")


def save_upload(stream, filename):
    path = UPLOAD_DIR / filename
    with open(path, "wb") as f:
        data = stream.read()
        f.write(data)
    return path, len(data)


def get_round():
    if ROUND_FILE.exists():
        return int(ROUND_FILE.read_text().strip())
    return 0


def bump_round():
    r = get_round() + 1
    ROUND_FILE.write_text(str(r))
    return r


@app.route("/status", methods=["GET"])
def status():
    files = [p.name for p in UPLOAD_DIR.glob("*") if p.suffix in ALLOWED_EXT]
    sys_stats = metrics.log_system_stats()
    return jsonify({
        "uploads": files,
        "aggregated_exists": AGG_PATH.exists(),
        "round": get_round(),
        "system_stats": sys_stats
    })


@app.route("/upload", methods=["POST"])
def upload():
    token = request.form.get("token")
    if token != app.config["AUTH_TOKEN"]:
        return abort(401, "Invalid token")

    node_id = request.form.get("node_id")
    if not node_id:
        return abort(400, "Missing node_id")

    if "file" not in request.files:
        return abort(400, "No file part")
    file = request.files["file"]
    fname = file.filename or f"{node_id}.pth"
    ext = Path(fname).suffix
    if ext not in ALLOWED_EXT:
        fname += ".pth" if not ext else ""

    try:
        with lock:
            saved, fsize = save_upload(file.stream, f"{node_id}{Path(fname).suffix}")
            metrics.log_client_connection(node_id, "upload", fsize, success=True)
            auto_aggregate()
        return jsonify({"saved_as": saved.name})
    except Exception as e:
        metrics.log_client_connection(node_id, "upload", success=False, error_msg=str(e))
        return abort(500, f"Upload failed: {e}")


def auto_aggregate():
    start = time.time()
    files = sorted([p for p in UPLOAD_DIR.glob("*") if p.suffix in ALLOWED_EXT])

    if CENTRAL_MODEL_PATH.exists():
        files.append(CENTRAL_MODEL_PATH)

    if len(files) < 2:
        return

    state_dicts = []
    for p in files:
        try:
            sd = torch.load(p, map_location="cpu")
            if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
                sd = sd["state_dict"]
            if not isinstance(sd, dict):
                print(f"[WARN] {p.name} is not a state_dict, skipping")
                continue
            state_dicts.append(sd)
        except Exception as e:
            print(f"[ERROR] Failed to load {p.name}: {e}")

    if not state_dicts:
        return

    keys = set(state_dicts[0].keys())
    for sd in state_dicts[1:]:
        keys &= set(sd.keys())
    if not keys:
        print("[ERROR] No common keys across models")
        return

    avg_sd = {}
    for k in keys:
        tensors = [sd[k].float().cpu() for sd in state_dicts]
        shapes = {tuple(t.shape) for t in tensors}
        if len(shapes) != 1:
            print(f"[ERROR] Shape mismatch for {k}: {shapes}")
            return
        stacked = torch.stack(tensors, dim=0)
        avg_sd[k] = torch.mean(stacked, dim=0)

    duration = time.time() - start
    round_num = bump_round()
    torch.save({"state_dict": avg_sd}, AGG_PATH)
    model_size = AGG_PATH.stat().st_size
    metrics.log_aggregation(round_num, len(state_dicts), model_size, duration, success=True)

    print(f"[INFO] Aggregated {len(state_dicts)} models -> {AGG_PATH} (round {round_num})")

    # cleanup old uploads (workers only, keep central if needed)
    for p in files:
        if p != CENTRAL_MODEL_PATH and p.exists():
            p.unlink()
            print(f"[INFO] Deleted {p}")


@app.route("/download", methods=["GET"])
def download():
    token = request.args.get("token")
    if token != app.config["AUTH_TOKEN"]:
        return abort(401, "Invalid token")
    if not AGG_PATH.exists():
        return abort(404, "No aggregated model found")
    return send_file(str(AGG_PATH), as_attachment=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--token", required=True, help="Simple shared auth token")
    args = parser.parse_args()
    ensure_dirs()
    app.config["AUTH_TOKEN"] = args.token
    app.run(host=args.host, port=args.port)
