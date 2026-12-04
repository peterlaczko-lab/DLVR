# file management and shit
import os
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import cv2
from torchvision import transforms
from torchvision.transforms import v2
import torchvision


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

# apo files that are excluded: both files of the 19 pairs with conflicting masks,
# plus image_1015.tif (a copy of image_1014.tif). Only valid for the apo folders!
APO_EXCLUDE = {
    "image_0691.tif", "image_0693.tif", "image_0694.tif", "image_0695.tif", 
    "image_0697.tif", "image_0698.tif", "image_0699.tif", "image_0700.tif", 
    "image_0701.tif", "image_0702.tif", "image_0703.tif", "image_0704.tif", 
    "image_0705.tif", "image_0706.tif", "image_0707.tif", "image_0708.tif", 
    "image_0709.tif", "image_0710.tif", "image_0711.tif", "image_0906.tif", 
    "image_0907.tif", "image_0909.tif", "image_0910.tif", "image_0911.tif", 
    "image_0912.tif", "image_0913.tif", "image_0914.tif", "image_0915.tif", 
    "image_0916.tif", "image_0917.tif", "image_0918.tif", "image_0919.tif", 
    "image_0920.tif", "image_0921.tif", "image_0922.tif", "image_0923.tif", 
    "image_0924.tif", "image_0925.tif", "image_1015.tif"
}

def get_images(path, exclude=None):
    # returns sorted list of full image paths of .tifs in dir of given path.
    # For the apo image and mask folders, the files in APO_EXCLUDE are skipped
    # automatically. Pass exclude=() to get every file.
    if exclude is None:
        folder_name = os.path.basename(os.path.normpath(path))
        exclude = APO_EXCLUDE if folder_name.startswith("apo_") else ()
    image_files = [os.path.join(path, f) for f in \
                   os.listdir(path) if f[-4:] == ".tif" and f not in exclude]
    return sorted(image_files)



# create custom dataset class...
class cool_dataset_class(Dataset):
    def __init__(self, img_paths, msk_paths, img_size = (512, 512), augment=False):
        # initialize object
        self.img_paths  = img_paths
        self.msk_paths  = msk_paths
        self.img_size   = img_size
        self.augment    = augment

    def __len__(self):
        return len(self.img_paths)


    def __getitem__(self, idx): # needed to iterate
        # load image and mask and convert to grayscale
        img = Image.open(self.img_paths[idx]).convert("L")
        msk = Image.open(self.msk_paths[idx]).convert("L")

        # define helpers
        norm = transforms.Normalize(mean=MEAN, std=STD)
        transform = v2.Compose([
                        v2.RandomRotation(degrees=25),
                        #v2.RandomResizedCrop(size=self.img_size),
                        v2.RandomHorizontalFlip(p=0.5),
                        #v2.ColorJitter(brightness=0.5, contrast=0.5)
                    ])

        img = torch.from_numpy(cv2.resize(np.asarray(img), self.img_size)).unsqueeze(0)
        msk = torch.from_numpy(cv2.resize(np.asarray(msk), self.img_size)).unsqueeze(0)

        img_tv = torchvision.tv_tensors.Image(img)
        msk_tv = torchvision.tv_tensors.Mask(msk)
        
        if self.augment:
            aug_img, aug_msk = transform(img_tv, msk_tv)
            aug_img = norm(aug_img / 255).float()
            aug_msk = (aug_msk > 127).float()
            return aug_img, aug_msk
                 
    

        # normalize
        img = norm(img / 255).float()
        msk = (msk > 127).float()

        return img, msk
            



    def showitem(self, idx):
        img, msk = self.__getitem__(idx)
        img = img[0]
        msk = msk[0]
        fig, axs = plt.subplots(1,2)
        axs[0].imshow(img, cmap="gray")
        axs[1].imshow(msk, cmap="gray")
