# file management and shit
import os
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import cv2
from torchvision import transforms


def get_mean_and_sd(img_paths):
    values = np.concatenate(
        [Image.open(img).getdata() for img in img_paths], 
        axis=0
    ) / 255.
    return np.mean(values, axis=0), np.std(values, axis=0)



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
        mean, std = img.mean(), img.std() 
        # TODO: every image should be normed with the same mean and std, right?

        
        norm = transforms.Normalize(mean=mean, std=std)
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
