import torch
import torch.nn as nn

class super_cool_loss_combo(nn.Module):

    def __init__(self, epsilon=1e-5):
        super(super_cool_loss_combo, self).__init__()
        self.epsilon= epsilon # smoothing param

    def diceloss(self, pred, target):
        e = self.epsilon

        # DICE loss/IoU
        intersection = torch.sum(torch.mul(pred, target), dim=(2,3)) # sum over height and width
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = 1 - (2*intersection + e)/(union + e)

        return dice.mean()

    def forward(self, pred, target):
        # expects TENSOR inputs of size B x C x W x H
        
        # binary cross entropy
        #bceloss = nn.BCEWithLogitsLoss() # with LOGITS so without sigmoid
        bceloss = nn.BCELoss()
        bce = bceloss(torch.sigmoid(pred), target)

        # dice
        dice = self.diceloss(pred, target)

        # could add weight to these 
        # could implement loss functions for matching physical params if we get them

        return bce + dice

    