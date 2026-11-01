import pandas as pd
from src.training import *
from src.UNet import *
from datetime import datetime
from src.dataloading import *
import time


def run_experiment(exp_name, seed, batchsize, n_epochs, device, img_path, msk_path):
    date=datetime.today().strftime('%Y-%m-%d')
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
        train_loss, val_loss = train_1_epoch(epoch=epoch, n_epochs=n_epochs,
                                             model=model, device=device, 
                                             train_loader=train_loader, 
                                             val_loader=val_loader)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch"].append(epoch+1)
        history["runtime_ms"].append((start-time.time()) * 1e3)
    
    
    config = f"name={exp_name}; date={date}; seed={seed}; \
            batchsize={batchsize}; n_epochs={n_epochs}; \
            lr=0.01; optimizer=SGD"

    save_exp_log(exp_name=exp_name, seed=seed, batchsize=batchsize, 
                 loss_history=history, config=config)


def save_exp_log(exp_name, seed, config, loss_history, date):
    val_loss = loss_history["val_loss"]
    tr_loss = loss_history["train_loss"]
    epoch = loss_history["epoch"]
    time_hist = loss_history["runtime_ms"]
    
    
    log = pd.DataFrame()
    log["config"] = config
    log["epoch"] = epoch
    log["val_loss"] = val_loss
    log["train_loss"] = tr_loss
    log["runtime_ms"] = time_hist

    with open("logs/" + exp_name + "_" + date + "_" + seed + ".csv", "wb") as f:
        log.to_csv(f, index=False)