import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Load JSON data
with open('D:/Projects/dai/aggregated/worker2_metrics_v1.json', 'r') as f:
    data = json.load(f)

# Extract data for plotting and summary
epochs = [epoch_data['epoch'] for epoch_data in data['epochs']]
train_loss = [epoch_data['train_loss'] for epoch_data in data['epochs']]
val_loss = [epoch_data['val_loss'] for epoch_data in data['epochs']]
val_acc = [epoch_data['val_acc'] * 100 for epoch_data in data['epochs']]  # % accuracy
cpu_percent = [epoch_data['cpu_percent'] for epoch_data in data['epochs']]
ram_used = [epoch_data['ram_used_gb'] for epoch_data in data['epochs']]
swap_used = [epoch_data['swap_used_gb'] for epoch_data in data['epochs']]
disk_read = [epoch_data['disk_read_mb'] for epoch_data in data['epochs']]
disk_write = [epoch_data['disk_write_mb'] for epoch_data in data['epochs']]

# --- Plot Train & Validation Loss ---
plt.figure(figsize=(10, 6))
plt.plot(epochs, train_loss, label='Train Loss', marker='o')
plt.plot(epochs, val_loss, label='Validation Loss', marker='x')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Train vs Validation Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('D:/Projects/dai/aggregated/worker2_charts/train_vs_val_loss.png', dpi=300)
plt.close()

# --- Plot Validation Accuracy ---
plt.figure(figsize=(10, 6))
plt.plot(epochs, val_acc, color='green', label='Validation Accuracy (%)', marker='s')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Validation Accuracy Over Epochs')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('D:/Projects/dai/aggregated/worker2_charts/validation_accuracy.png', dpi=300)
plt.close()

# --- Plot CPU Usage ---
plt.figure(figsize=(10, 6))
plt.plot(epochs, cpu_percent, color='orange', label='CPU Usage (%)', marker='d')
plt.xlabel('Epoch')
plt.ylabel('CPU Usage (%)')
plt.title('CPU Usage Over Epochs')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('D:/Projects/dai/aggregated/worker2_charts/cpu_usage.png', dpi=300)
plt.close()

# --- Plot RAM Usage ---
plt.figure(figsize=(10, 6))
plt.plot(epochs, ram_used, color='purple', label='RAM Used (GB)', marker='^')
plt.xlabel('Epoch')
plt.ylabel('RAM Used (GB)')
plt.title('RAM Usage Over Epochs')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('D:/Projects/dai/aggregated/worker2_charts/ram_usage.png', dpi=300)
plt.close()

# --- Plot Swap Usage ---
plt.figure(figsize=(10, 6))
plt.plot(epochs, swap_used, color='blue', label='Swap Used (GB)', marker='v')
plt.xlabel('Epoch')
plt.ylabel('Swap Used (GB)')
plt.title('Swap Usage Over Epochs')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('D:/Projects/dai/aggregated/worker2_charts/swap_usage.png', dpi=300)
plt.close()

# --- Save Detailed Summary Table as CSV ---
summary_df = pd.DataFrame({
    'Epoch': epochs,
    'Train Loss': train_loss,
    'Validation Loss': val_loss,
    'Validation Accuracy (%)': val_acc,
    'CPU Usage (%)': cpu_percent,
    'RAM Used (GB)': ram_used,
    'Swap Used (GB)': swap_used,
    'Disk Read (MB)': disk_read,
    'Disk Write (MB)': disk_write
})
summary_df.to_csv('D:/Projects/dai/aggregated/worker2_charts/training_summary.csv', index=False)

# --- Generate Textual Summary ---
with open('training_summary.txt', 'w') as file:
    file.write(f"Train Loss (Min, Max, Avg): {np.min(train_loss):.4f}, {np.max(train_loss):.4f}, {np.mean(train_loss):.4f}/n")
    file.write(f"Validation Loss (Min, Max, Avg): {np.min(val_loss):.4f}, {np.max(val_loss):.4f}, {np.mean(val_loss):.4f}/n")
    file.write(f"Validation Accuracy (Min, Max, Avg): {np.min(val_acc):.2f}%, {np.max(val_acc):.2f}%, {np.mean(val_acc):.2f}%/n")
    file.write(f"CPU Usage (Min, Max, Avg): {np.min(cpu_percent):.2f}%, {np.max(cpu_percent):.2f}%, {np.mean(cpu_percent):.2f}%/n")
    file.write(f"RAM Used (Min, Max, Avg): {np.min(ram_used):.2f} GB, {np.max(ram_used):.2f} GB, {np.mean(ram_used):.2f} GB/n")
    file.write(f"Swap Used (Min, Max, Avg): {np.min(swap_used):.2f} GB, {np.max(swap_used):.2f} GB, {np.mean(swap_used):.2f} GB/n")
    file.write(f"Disk Read (Min, Max, Avg): {np.min(disk_read):.2f} MB, {np.max(disk_read):.2f} MB, {np.mean(disk_read):.2f} MB/n")
    file.write(f"Disk Write (Min, Max, Avg): {np.min(disk_write):.2f} MB, {np.max(disk_write):.2f} MB, {np.mean(disk_write):.2f} MB/n")

# --- Generate Short Summary Table ---
short_summary = {
    "Metric": [
        "Max Validation Accuracy (%)",
        "Average Train Loss",
        "Average Validation Loss",
        "Average CPU Usage (%)",
        "Average RAM Used (GB)",
        "Average Swap Used (GB)"
    ],
    "Value": [
        f"{np.max(val_acc):.2f}",
        f"{np.mean(train_loss):.4f}",
        f"{np.mean(val_loss):.4f}",
        f"{np.mean(cpu_percent):.2f}",
        f"{np.mean(ram_used):.2f}",
        f"{np.mean(swap_used):.2f}"
    ]
}
short_summary_df = pd.DataFrame(short_summary)
short_summary_df.to_csv('D:/Projects/dai/aggregated/worker2_charts/short_training_summary.csv', index=False)

print("All outputs (charts, detailed table, textual summary, short summary) saved successfully.")