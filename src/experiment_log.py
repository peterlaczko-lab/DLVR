import pandas as pd
from src.training import *
from src.UNet import *
from src.dataloading import *
import time


def run_experiment(exp_name, seed, batchsize, n_epochs, device, img_path, msk_path):
    
    set_seed(seed)
    model = UNet(in_channels=1, out_channels=1).to(device)
    loss_fc = super_cool_loss_combo()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # get images
    imgs = get_images(img_path)
    msks = get_images(msk_path)
    # train/test split
    train_loader, val_loader = train_test_split(img_paths=imgs, 
                                                msk_paths=msks, 
                                                batchsize=batchsize)
    history = {"train_loss": [], "val_loss": [], "epoch": [], "runtime_ms": []}


    for epoch in range(n_epochs):
        start = time.time()
        train_loss, val_loss, lr = train_1_epoch(epoch=epoch, n_epochs=n_epochs,
                                             model=model, device=device, 
                                             train_loader=train_loader, 
                                             val_loader=val_loader)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch"].append(epoch+1)
        history["runtime_ms"].append((time.time()-start) * 1e3)
        history["learning_rate"].append(lr)

    return history, model


def save_exp_log(exp_name, seed, config, loss_history, date):
    print(config)
    val_loss = loss_history["val_loss"]
    tr_loss = loss_history["train_loss"]
    epoch = loss_history["epoch"]
    time_hist = loss_history["runtime_ms"]
    lr = loss_history["learning_rate"]
    dice = loss_history["DICE"]
    IoU = loss_history["IoU"]
    accuracy = loss_history["accuracy"]         
    precision = loss_history["precision"]
    recall = loss_history["recall"]
    f1 = loss_history["F1"]
    custom_dice = loss_history["custom_dice"]
    
    log = pd.DataFrame()
    log["config"] = [config]*len(epoch)
    log["epoch"] = epoch
    log["val_loss"] = val_loss
    log["train_loss"] = tr_loss
    log["runtime_ms"] = time_hist
    log["learning_rate"] = lr
    log["DICE"] = dice
    log["IoU"] = IoU
    log["accuracy"] = accuracy
    log["precision"] = precision
    log["recall"] = recall
    log["f1-score"] = f1
    log["custom_dice"] = custom_dice
    #print(log)

    with open("logs/" + exp_name + "_" + date + "_" + str(seed) + ".csv", "wb") as f:
        log.to_csv(f, index=False)