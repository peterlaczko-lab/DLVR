# file management and shit
import os
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import cv2
from torchvision import transforms


# dataset-wide (apo and fasc train images, not test images) mean and std
# from running below function
MEAN = 0.224060050147292
STD = 0.2005139141456239
# command:
#paths = (get_images("data/apo_imgs_v1/apo_images_new_model_v1") + get_images("data/fasc_imgs_v1/fasc_images_new_model_v1"))
#mean, std = get_mean_and_sd(paths)


def get_mean_and_sd(img_paths):
    # getting std like this https://en.wikipedia.org/wiki/Standard_deviation
    import math
    value_sum, total_pixels = 0, 0
    for img_path in img_paths:
        img = np.asarray(Image.open(img_path).convert("L"))/255
        value_sum += np.sum(img)
        total_pixels += (img.shape[0]*img.shape[1])
    mean = value_sum/total_pixels

    dev_sum = 0
    # std = sqrt(mean squared deviation from mean)
    for img_path in img_paths:
        img = np.asarray(Image.open(img_path).convert("L"))/255
        dev_sum += np.sum(pow(img-mean, 2))
    std = math.sqrt(dev_sum/total_pixels)

    return mean, std




def get_images(path):
    # returns sorted list of full image paths of .tifs in dir of given path
    # FIX: before, this always looked inside the apo folder (apo_img_path),
    # no matter which folder we gave it.
    # so the fasc and test lists got the wrong file names
    # (fasc had 1048 files instead of 2761, test pointed to files that don't exist)
    # now it looks in the folder we actually give it
    image_files = [os.path.join(path, f) for f in \
                   os.listdir(path) if f[-4:]==".tif"]
    return sorted(image_files)



# create custom dataset class...
class cool_dataset_class(Dataset):
    def __init__(self, img_paths, msk_paths, img_size = (512, 512)):
        # initialize object
        self.img_paths  = img_paths
        self.msk_paths  = msk_paths
        self.img_size   = img_size

    def __len__(self):
        return len(self.img_paths)


    def __getitem__(self, idx): # needed to iterate
        # load image and mask and convert to grayscale
        img = Image.open(self.img_paths[idx]).convert("L")
        msk = Image.open(self.msk_paths[idx]).convert("L")

        # resize to given size
        img = cv2.resize(np.asarray(img), self.img_size) / 255.0 # get vals betw. 0 and 1
        msk = (cv2.resize(np.asarray(msk), self.img_size) > 127) # set to 0s and 1s based on threshold

        # normalize
        norm = transforms.Normalize(mean=MEAN, std=STD)
        img = norm(torch.from_numpy(img).float().unsqueeze(0))


        return img, \
            torch.from_numpy(msk).float().unsqueeze(0)



    def showitem(self, idx):
        img, msk = self.__getitem__(idx)
        img = img[0]
        msk = msk[0]
        fig, axs = plt.subplots(1,2)
        axs[0].imshow(img, cmap="gray")
        axs[1].imshow(msk, cmap="gray")
