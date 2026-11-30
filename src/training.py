from src.loss import super_cool_loss_combo
from src.dataloading import cool_dataset_class

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim.lr_scheduler import StepLR

import sys
import numpy as np
import random

def set_seed(seed):
    '''Makes weight initialisation and batch order reproducible.'''
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_test_split(img_paths, msk_paths, batchsize, val_fraction=0.1, img_size=(256, 256), augment=False):
    num_val = int(len(img_paths) * val_fraction)
    num_train = len(img_paths) - num_val
    train_set, val_set = random_split(
        list(zip(img_paths, msk_paths)), [num_train, num_val], \
            generator=torch.Generator().manual_seed(0))

    tr_imgs, tr_msks = zip(*train_set)
    vl_imgs, vl_msks = zip(*val_set)

    if augment:
        train_loader = DataLoader(torch.utils.data.ConcatDataset([
            cool_dataset_class(tr_imgs, tr_msks, img_size=img_size, augment = False),
            cool_dataset_class(tr_imgs, tr_msks, img_size=img_size, augment = True)]), # augment only training data
                                batch_size=batchsize, pin_memory=True, num_workers=0)
    else:
        train_loader = DataLoader(cool_dataset_class(tr_imgs, tr_msks, img_size=img_size, augment = False), 
                                batch_size=batchsize, pin_memory=True, num_workers=0)
    val_loader = DataLoader(cool_dataset_class(vl_imgs, vl_msks, img_size=img_size), 
                            batch_size=batchsize, pin_memory=True, num_workers=0)

    return train_loader, val_loader






def get_metrics(model, loader):
    '''Returns accuracy, precision, recall, Dice score, IoU, F1 score'''
    from torchmetrics.segmentation import GeneralizedDiceScore, DiceScore, HausdorffDistance
    from torchmetrics.classification import BinaryJaccardIndex, BinaryRecall, \
        BinaryPrecision, BinaryAccuracy, BinaryF1Score
    from torch.nn import BCELoss
    from src.loss import custom_dice
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    iou_metric = BinaryJaccardIndex().to(device)
    dice_metric = DiceScore(num_classes=2)
    gen_dice_metric = GeneralizedDiceScore(num_classes=2).to(device)
    custom_metric = custom_dice().to(device)
    acc_metric = BinaryAccuracy().to(device)
    F1_metric = BinaryF1Score().to(device)
    prec_metric = BinaryPrecision().to(device)
    rec_metric = BinaryRecall().to(device)
    BCE_metric = BCELoss().to(device)
    #haus_metric = HausdorffDistance(num_classes=2).to(device)

    dice_score, iou_score, acc_score, f1_score, prec_score, rec_score, BCE_score, gen_dice, custom_score = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    model.to(device)
    model.eval()

    dice_score = iou_score = acc_score = f1_score = 0.0
    prec_score = rec_score = BCE_score = gen_dice = custom_score = 0.0
    
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
<<<<<<< HEAD
            dice_score +=    dice_metric(outputs, masks)  *images.size(0)
            iou_score  +=     iou_metric(outputs, masks)  *images.size(0)
            acc_score  +=     acc_metric(outputs, masks)  *images.size(0)
            f1_score   +=      F1_metric(outputs, masks)  *images.size(0)
            prec_score +=    prec_metric(outputs, masks)  *images.size(0)
            rec_score  +=     rec_metric(outputs, masks)  *images.size(0)
            BCE_score  +=     BCE_metric(outputs, masks)  *images.size(0)

            gen_dice=gen_dice_metric(outputs, masks)
            # my custom dice...
            custom_score +=  custom_metric(outputs, masks).sum()
=======
            dice_score +=    dice_metric(outputs, masks) *images.size(0)
            iou_score +=     iou_metric(outputs, masks)  *images.size(0)
            acc_score +=     acc_metric(outputs, masks)  *images.size(0)
            f1_score +=      F1_metric(outputs, masks)   *images.size(0)
            prec_score +=    prec_metric(outputs, masks) *images.size(0)
            rec_score +=     rec_metric(outputs, masks)  *images.size(0)
            BCE_score +=     BCE_metric(outputs, masks)  *images.size(0)
            gen_dice  +=     gen_dice_metric(outputs, masks) *images.size(0)
            custom_score +=  custom_metric(outputs, masks)   *images.size(0)
>>>>>>> fbb8c0571774cbc0d0b0740eb35a2582881dad16
            #haus_score =    haus_metric(outputs, masks)     *images.size(0)



    return {"dice":         dice_score.to("cpu") / len(loader.dataset),
            "gen_dice":     gen_dice.to("cpu") / len(loader.dataset),
            "IoU":          iou_score.to("cpu") / len(loader.dataset),
            "accuracy":     acc_score.to("cpu") / len(loader.dataset),
            "F1-score":     f1_score.to("cpu") / len(loader.dataset),
            "precision":    prec_score.to("cpu") / len(loader.dataset),
            "recall":       rec_score.to("cpu") / len(loader.dataset),
            "BCE":          BCE_score.to("cpu") / len(loader.dataset),
            "custom_dice":  custom_score.mean().to("cpu") / len(loader.dataset)}
            #"hausdorff":    haus_score.to("cpu") / len(loader.dataset)}



def evaluate(model, loader):
    '''Returns (average loss) of `model` on the data in `loader`.'''
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    loss_fc = super_cool_loss_combo()
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = loss_fc(outputs, masks)
            total_loss += float(loss.item()) * images.size(0) 
            print(images.size(0), len(loader.dataset))
            #print(f"loss: {loss.item()}, batchsize: {images.size(0)}, total_loss: {total_loss}")
    return total_loss / len(loader.dataset)


def train_1_epoch(loss_fc, optimizer, epoch, n_epochs, model, device, train_loader, val_loader):
    
    model.train() # set to training mode
    running_loss = 0.0

    i = 0
    for images, masks in train_loader: # for each batch
        # progress bar
        t = train_loader.__len__()
        sys.stdout.write("\r epoch %-6s - [%-20s] %d%% " % (f"{epoch+1}/{n_epochs}", '='*int(20*(i+1)/t), int(100*((i+1)/t))))
        sys.stdout.flush()
    
        images, masks = images.to(device), masks.to(device)
    
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fc(outputs, masks)
        loss.backward()
        optimizer.step()
    
        running_loss += float(loss.item()) * images.size(0) # times batch size to correct for uneq. batches
        #print(f"loss: {loss.item()}, batchsize: {images.size(0)}, total_loss: {running_loss}")
        i += 1
    
    
    train_loss = running_loss / len(train_loader.dataset)
    val_loss = evaluate(model, val_loader)
    sep_train_loss = evaluate(model, train_loader)
    #val_metrics = get_metrics(model, val_loader)
    #print(val_metrics)

    print(f"- train_loss: {train_loss:.4f} / {sep_train_loss:.4f} "
          f"- val_loss: {val_loss:.4f}, lr = {optimizer.param_groups[0]['lr']}")

    return train_loss, val_loss, optimizer.param_groups[0]['lr']

    