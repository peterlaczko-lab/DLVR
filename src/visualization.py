from PIL import Image
import os

import numpy as np
import matplotlib.pyplot as plt

import torch



def plot_overlay(img_path, msk_path):
    img = Image.open(img_path).convert("L")
    msk = Image.open(msk_path).convert("L")


# checking that they match
#img = Image.open(apo_imgs[0])
#msk = Image.open(apo_msks[0])
#fig, axs = plt.subplots(1,2)
#axs[0].imshow(img)
#axs[1].imshow(msk)



# checking that they match
# idea: draw the mask in red on top of the image. if the red is on the right spot, they match
#
# problem: the image and the mask are often not the same size (?!)
#   e.g. apo image_0000: image is 1200x800 but the mask is 1152x864
#   (this is true for most of the pairs)
# so we stretch the mask to the same size as the image, then put it on top
# our dataset class later squishes both to 512x512 anyway,
# so if it lines up here, it should also line up when we train
from matplotlib.colors import ListedColormap

def show_overlay(img_path, msk_path, alpha=0.5):
    img = Image.open(img_path).convert("L")
    msk = Image.open(msk_path).convert("L")
    size_info = f"img {img.size}, mask {msk.size}"  # remember the original sizes for the title

    # make the mask the same size as the image
    # NEAREST = no blurry edges, mask stays only black and white
    msk = msk.resize(img.size, Image.NEAREST)
    msk = np.asarray(msk) > 127   # True where the mask is white, False everywhere else

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].imshow(img, cmap="gray"); axs[0].set_title("image")
    axs[1].imshow(msk, cmap="gray"); axs[1].set_title("mask (resized to image)")
    axs[2].imshow(img, cmap="gray")
    # hide the black part of the mask so we only paint the white part red on top of the image
    # alpha = how see-through the red is
    axs[2].imshow(np.ma.masked_where(~msk, msk), cmap=ListedColormap(["red"]), alpha=alpha)
    axs[2].set_title("overlay")
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{os.path.basename(img_path)}: {size_info}")
    plt.show()




def visualize_dataset_or_something(loader, n_samples):
    images, masks = next(iter(loader)) # goes to next batch
    print(f'Batch image shape: {images.shape}')   # (B, C, H, W), C is one so
    print(f'Batch mask shape:  {masks.shape}')

    fig, axs = plt.subplots(
        n_samples, 2,
        figsize=(8, n_samples*3)
    )
    for i in range(n_samples):
        img, msk = loader.dataset.__getitem__(i)
        axs[i][0].imshow(img[0], cmap="gray")
        axs[i][1].imshow(msk[0], cmap="gray")




def plot_loss(history):
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss curves")
    plt.legend()
    plt.show()





def bad_plot_loss(history, model, device, loader, idx=0):
    # broken rn
    model.eval()
    model.to(device)
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            #loss = loss_fn(outputs, masks)
            # copy back to cpu so we can visulize
            outputs = outputs.cpu()
            masks = masks.cpu()
            images = images.cpu()

            fig, axes = plt.subplots(2, 3, figsize=(10, 4))

            gs = axes[1, :].get_gridspec()
            # remove the underlying Axes
            for ax in axes[1, 0:2]:
                ax.remove()
            axbig = fig.add_subplot(gs[1, 0:2])

            axes[0][0].imshow(image, cmap="gray")
            axes[0][0].set_title("original image")
            axes[0][1].imshow((output), cmap="gray")
            axes[0][1].set_title("prediction")
            axes[0][2].imshow(mask, cmap="gray")
            axes[0][2].set_title("original mask")

            axbig.plot(history["train_loss"], label="train")
            axbig.plot(history["val_loss"], label="validation")
            axbig.set_xlabel("Epoch")
            axbig.set_ylabel("Loss")
            axbig.legend()
            axbig.set_title("Loss curves")

            fig.tight_layout()
            fig.show()
            break


