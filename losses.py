import torch
import torch.nn as nn

class PhysicsInformedBatteryLoss(nn.Module):
    def __init__(self, physics_weight=2.0):
        super().__init__()
        # nn.L1Loss is the PyTorch function for MAE (Mean Absolute Error)
        self.mae = nn.L1Loss() 
        self.physics_weight = physics_weight

    def forward(self, pred_soh, true_soh, pred_rul, true_rul, pred_vi, true_vi, z_seq):
        # 1. Calculate Individual MAE Losses (These will be backpropagated)
        loss_soh = self.mae(pred_soh, true_soh)
        loss_rul = self.mae(pred_rul, true_rul)
        loss_vi = self.mae(pred_vi, true_vi)

        # 2. Physics Penalty
        z_diff = torch.diff(z_seq, dim=2) 
        loss_physics = self.physics_weight * torch.mean(torch.abs(z_diff)) 
                     
        # 3. Calculate RMSE for paper metrics (NO GRAD)
        with torch.no_grad():
            soh_rmse = torch.sqrt(torch.mean((pred_soh - true_soh)**2))
            rul_rmse = torch.sqrt(torch.mean((pred_rul - true_rul)**2))
                     
        # Notice: We are no longer combining them! We return them individually.
        return loss_soh, loss_rul, loss_vi, loss_physics, soh_rmse, rul_rmse