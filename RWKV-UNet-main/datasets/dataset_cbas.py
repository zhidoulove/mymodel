import os
import random
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.ndimage import zoom
from torch.utils.data import Dataset
from skimage import transform


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k, axes=(0, 1))
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-30, 30)
    image = ndimage.rotate(image, angle, axes=(0, 1), order=1, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


def random_brightness_contrast(image, label):
    brightness_factor = np.random.uniform(-0.2, 0.2)
    image = image * (1 + brightness_factor)
    contrast_factor = np.random.uniform(0.8, 1.2)
    image_mean = image.mean(axis=(0, 1), keepdims=True)
    image = (image - image_mean) * contrast_factor + image_mean
    image = np.clip(image, 0, 1)
    return image, label


def random_crop(image, label):
    x, y = image.shape[:2]
    crop_ratio = np.random.uniform(0.8, 1.0)
    crop_size = (max(1, int(x * crop_ratio)), max(1, int(y * crop_ratio)))
    x_start = np.random.randint(0, x - crop_size[0] + 1)
    y_start = np.random.randint(0, y - crop_size[1] + 1)
    image_crop = image[x_start:x_start + crop_size[0], y_start:y_start + crop_size[1], :]
    label_crop = label[x_start:x_start + crop_size[0], y_start:y_start + crop_size[1]]
    image = transform.resize(image_crop, (x, y, image.shape[2]), order=1, preserve_range=True)
    label = transform.resize(label_crop, (x, y), order=0, preserve_range=True)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        if random.random() > 0.7:
            image, label = random_rotate(image, label)
        if random.random() > 0.7:
            image, label = random_brightness_contrast(image, label)
        if random.random() > 0.7:
            image, label = random_crop(image, label)
        x, y = image.shape[:2]
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y, 1), order=1)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)).astype(np.float32))
        label = torch.from_numpy(np.ascontiguousarray(label).astype(np.uint8))
        sample = {'image': image, 'label': label}
        return sample


class CBAS_dataset(Dataset):
    def __init__(self, base_dir, split, list_dir=None, transform=None):
        self.transform = transform
        self.split = split
        self.base_dir = base_dir
        subset_candidates = ['Train', 'train'] if self.split.find('train') != -1 else ['Test', 'test']
        image_dir_candidates = []
        mask_dir_candidates = []
        for subset in subset_candidates:
            image_dir_candidates.extend([
                os.path.join(self.base_dir, subset, 'Images'),
                os.path.join(self.base_dir, subset, 'images'),
            ])
            mask_dir_candidates.extend([
                os.path.join(self.base_dir, subset, 'Masks'),
                os.path.join(self.base_dir, subset, 'masks'),
            ])
        self.image_dir = next((path for path in image_dir_candidates if os.path.isdir(path)), image_dir_candidates[0])
        self.mask_dir = next((path for path in mask_dir_candidates if os.path.isdir(path)), mask_dir_candidates[0])
        image_files = sorted([file_name for file_name in os.listdir(self.image_dir) if file_name.lower().endswith('.png')])
        mask_files = {os.path.splitext(file_name)[0] for file_name in os.listdir(self.mask_dir) if file_name.lower().endswith('.png')}
        self.sample_list = [os.path.splitext(file_name)[0] for file_name in image_files if os.path.splitext(file_name)[0] in mask_files]
        if len(self.sample_list) == 0:
            raise RuntimeError('No image-mask pairs found in {}'.format(self.base_dir))
        print('total {} samples'.format(len(self.sample_list)))

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case_name = self.sample_list[idx]
        image_path = os.path.join(self.image_dir, case_name + '.png')
        mask_path = os.path.join(self.mask_dir, case_name + '.png')
        image = np.array(Image.open(image_path).convert('RGB'), dtype=np.float32) / 255.0
        label = np.array(Image.open(mask_path).convert('L'), dtype=np.uint8)
        label = (label > 0).astype(np.uint8)
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        else:
            sample['image'] = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)).astype(np.float32))
            sample['label'] = torch.from_numpy(np.ascontiguousarray(label).astype(np.uint8))
        sample['case_name'] = case_name
        return sample
