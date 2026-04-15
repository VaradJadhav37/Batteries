import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import time
from tqdm import tqdm
from torch.utils.data import DataLoader
from model import BatteryNet
from dataset import OxfordDataset
from sklearn.metrics import mean_squared_error


def train_model(data_dir, metadata_csv, save_dir):

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  
  dataset = OxfordDataset(data_dir, metadata_csv)
  # Reduce batch size to 4 to prevent previously seen CUDA OOM
  loader = DataLoader(dataset, batch_size=4, shuffle=True)
  
  model = BatteryNet().to(device)
  
  optimizer = optim.Adam(model.parameters(), lr=1e-4)
  mae = nn.L1Loss()
  
  history = []
  
  print(f"\n?? Training on: {device}")
  if device.type == "cuda":
      print(f"?? GPU: {torch.cuda.get_device_name(0)}")
      print(f"?? Initial VRAM: {torch.cuda.memory_allocated() / 1024**2:.2f} MiB / {torch.cuda.get_device_properties(0).total_memory / 1024**2:.2f} MiB")

  for epoch in range(50):
      epoch_start = time.time()
      model.train()
      
      total_loss = 0
      total_soh_mae = 0
      total_rul_mae = 0
      total_kl_loss = 0
      
      pbar = tqdm(loader, desc=f"Epoch {epoch+1}/50", unit="batch")
      
      for x, y_soh, y_rul, _ in pbar:
          x, y_soh, y_rul = x.to(device), y_soh.to(device), y_rul.to(device)
          optimizer.zero_grad()
          
          pred_soh, pred_rul = model(x)
          
          soh_loss_val = mae(pred_soh, y_soh)
          rul_loss_val = mae(pred_rul, y_rul)
          data_loss = soh_loss_val + 2 * rul_loss_val
          
          kl_loss = sum(m.kl_loss() for m in model.modules() if hasattr(m, "kl_loss"))
          kl_loss_weighted = 1e-6 * kl_loss
          
          loss = data_loss + kl_loss_weighted
          
          loss.backward()
          optimizer.step()
          
          total_loss += loss.item()
          total_soh_mae += soh_loss_val.item()
          total_rul_mae += rul_loss_val.item()
          total_kl_loss += kl_loss.item() if isinstance(kl_loss, torch.Tensor) else kl_loss
          
          pbar.set_postfix({"loss": f"{loss.item():.4f}"})

      avg_loss = total_loss / len(loader)
      avg_soh = total_soh_mae / len(loader)
      avg_rul = total_rul_mae / len(loader)
      avg_kl = total_kl_loss / len(loader)
      
      elapsed = time.time() - epoch_start
      
      # --- DEBUG REPORT ---
      print(f"\n?? DEBUG REPORT - EPOCH {epoch+1}")
      print(f"?? Duration:   {elapsed:.2f}s")
      print(f"?? Total Loss: {avg_loss:.6f}")
      print(f"?? SOH MAE:    {avg_soh:.6f}")
      print(f"?? RUL MAE:    {avg_rul:.6f}")
      print(f"?? KL Loss:    {avg_kl:.6f}")
      
      if device.type == "cuda":
          mem = torch.cuda.memory_allocated() / 1024**2
          print(f"?? VRAM Usage: {mem:.2f} MiB")
      print("-" * 30 + "\n")
      
      history.append(avg_loss)
  
  save_path = os.path.join(save_dir, "model.pth")
  torch.save(model.state_dict(), save_path)
  return save_path