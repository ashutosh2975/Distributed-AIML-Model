#!/usr/bin/env python3
"""
Worker client with comprehensive metrics logging
"""
import sys
import argparse
import requests
import time, json, os
import psutil
import threading
from pathlib import Path

class WorkerMetrics:
    def __init__(self, node_id):
        self.node_id = node_id
        self.metrics_file = f"{node_id}_worker_metrics.json"
        self.metrics = {
            "node_id": node_id,
            "communication_events": [],
            "system_stats": [],
            "start_time": time.time(),
            "version": "v2_distributed"
        }
    
    def log_communication(self, event, file_size_bytes, duration_sec, direction, status="success", error_msg=""):
        """Log communication metrics"""
        entry = {
            "event": event,
            "timestamp": time.time(),
            "file_size_mb": round(file_size_bytes / (1024 * 1024), 4),
            "duration_sec": round(duration_sec, 4),
            "throughput_mbps": round((file_size_bytes * 8) / (duration_sec * 1000000), 4) if duration_sec > 0 else 0,
            "direction": direction,
            "status": status,
            "error_msg": error_msg
        }
        self.metrics["communication_events"].append(entry)
        self._save_metrics()
        return entry
    
    def log_system_stats(self):
        """Log current system statistics"""
        try:
            stats = {
                "timestamp": time.time(),
                "cpu_percent": psutil.cpu_percent(),
                "cpu_per_core": psutil.cpu_percent(percpu=True),
                "ram_percent": psutil.virtual_memory().percent,
                "ram_used_gb": round(psutil.virtual_memory().used / (1024 ** 3), 2),
                "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
                "disk_io": psutil.disk_io_counters()._asdict() if psutil.disk_io_counters() else {},
                "network_io": psutil.net_io_counters()._asdict() if psutil.net_io_counters() else {}
            }
            self.metrics["system_stats"].append(stats)
            self._save_metrics()
            return stats
        except Exception as e:
            print(f"Error logging system stats: {e}")
            return {}
    
    def _save_metrics(self):
        """Save metrics to file"""
        try:
            with open(self.metrics_file, 'w') as f:
                json.dump(self.metrics, f, indent=2)
        except Exception as e:
            print(f"Error saving metrics: {e}")
    
    def get_summary(self):
        """Get summary statistics"""
        if not self.metrics["communication_events"]:
            return {}
        
        uploads = [e for e in self.metrics["communication_events"] if e["direction"] == "upload"]
        downloads = [e for e in self.metrics["communication_events"] if e["direction"] == "download"]
        
        successful_uploads = [e for e in uploads if e["status"] == "success"]
        successful_downloads = [e for e in downloads if e["status"] == "success"]
        
        return {
            "total_uploads": len(uploads),
            "total_downloads": len(downloads),
            "successful_uploads": len(successful_uploads),
            "successful_downloads": len(successful_downloads),
            "avg_upload_throughput_mbps": round(sum(e["throughput_mbps"] for e in successful_uploads) / len(successful_uploads), 4) if successful_uploads else 0,
            "avg_download_throughput_mbps": round(sum(e["throughput_mbps"] for e in successful_downloads) / len(successful_downloads), 4) if successful_downloads else 0,
            "total_data_sent_mb": round(sum(e["file_size_mb"] for e in uploads), 4),
            "total_data_received_mb": round(sum(e["file_size_mb"] for e in downloads), 4),
            "total_communication_time": round(sum(e["duration_sec"] for e in self.metrics["communication_events"]), 4),
            "uptime_seconds": round(time.time() - self.metrics["start_time"], 4)
        }

# Global metrics instance
metrics = None

def periodic_system_stats():
    """Periodically log system statistics"""
    while True:
        if metrics:
            metrics.log_system_stats()
        time.sleep(30)  # Log every 30 seconds

def upload(server_base, token, node_id, file_path):
    url = f"{server_base}/upload"
    try:
        size_bytes = os.path.getsize(file_path)
        start = time.time()

        files = {"file": open(file_path, "rb")}
        data = {"token": token, "node_id": node_id}
        r = requests.post(url, files=files, data=data, timeout=120)
        r.raise_for_status()

        duration = time.time() - start
        if metrics:
            metrics.log_communication("upload", size_bytes, duration, "upload", "success")
        return r.json()
        
    except Exception as e:
        duration = time.time() - start if 'start' in locals() else 0
        if metrics:
            metrics.log_communication("upload", size_bytes, duration, "upload", "error", str(e))
        raise

def aggregate_trigger(server_base, token):
    url = f"{server_base}/aggregate"
    try:
        start = time.time()
        r = requests.post(url, data={"token": token}, timeout=300)
        r.raise_for_status()
        duration = time.time() - start
        
        if metrics:
            metrics.log_communication("aggregate_trigger", 0, duration, "request", "success")
        return r.json()
    except Exception as e:
        duration = time.time() - start if 'start' in locals() else 0
        if metrics:
            metrics.log_communication("aggregate_trigger", 0, duration, "request", "error", str(e))
        raise

def download(server_base, token, out_path, node_id):
    url = f"{server_base}/download"
    start = time.time()
    try:
        r = requests.get(url, params={"token": token}, stream=True, timeout=120)
        if r.status_code != 200:
            r.raise_for_status()
        
        out = Path(out_path)
        size_bytes = 0
        with open(out, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    size_bytes += len(chunk)
                    f.write(chunk)
        
        duration = time.time() - start
        if metrics:
            metrics.log_communication("download", size_bytes, duration, "download", "success")
        return out
        
    except Exception as e:
        duration = time.time() - start
        if metrics:
            metrics.log_communication("download", 0, duration, "download", "error", str(e))
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True, help="host:port (e.g. 192.168.137.1:5000)")
    parser.add_argument("--token", required=True)
    parser.add_argument("--node_id", help="Node identifier")
    parser.add_argument("--file", help="local model file to upload (PyTorch .pt/.pth)")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--aggregate", action="store_true", help="trigger central aggregation")
    parser.add_argument("--download", action="store_true", help="download aggregated model")
    parser.add_argument("--out", default="aggregated_download.pt", help="where to save downloaded aggregated model")
    args = parser.parse_args()

    # Initialize metrics
    if args.node_id:
        metrics = WorkerMetrics(args.node_id)
        # Start system monitoring thread
        stats_thread = threading.Thread(target=periodic_system_stats, daemon=True)
        stats_thread.start()

    server_base = f"http://{args.server}"
    
    if args.upload:
        if not args.node_id or not args.file:
            print("Error: --node_id and --file are required for upload")
            sys.exit(1)
        print("Uploading...", args.file)
        r = upload(server_base, args.token, args.node_id, args.file)
        print("Upload response:", r)
    
    if args.aggregate:
        print("Triggering aggregation on server...")
        r = aggregate_trigger(server_base, args.token)
        print("Aggregation response:", r)
    
    if args.download:
        node_id = args.node_id or "unknown"
        print("Downloading aggregated model to", args.out)
        outp = download(server_base, args.token, args.out, node_id)
        print("Saved aggregated model to", outp)
    
    # Print summary if metrics were collected
    if metrics:
        summary = metrics.get_summary()
        print("\n=== Worker Metrics Summary ===")
        for key, value in summary.items():
            print(f"{key}: {value}")