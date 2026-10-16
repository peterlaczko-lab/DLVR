import torch
import torch.nn as nn

class super_cool_loss_combo(nn.Module):

    def __init__(self, alpha=127):
        super(super_cool_loss_combo, self).__init__()
        self.alpha = alpha

    def forward(self, pred, target):
        # expects TENSOR inputs of size B x C x W x H
        
        pred = torch.sigmoid(pred) # BCE expects numbers between 0 and 1
        
        # binary cross entropy
        criterion = nn.BCELoss() # TODO are we using BCE or CE??? 
        bce = criterion(pred, target)

        # DICE loss/IoU
        intersection = torch.sum(torch.mul(pred, target))
        union = torch.sum(pred.pow(2) + target.pow(2))
        
        dice = 1 - 2*intersection/union

        return bce + dice

    