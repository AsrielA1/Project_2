import os
import numpy as np
from PIL import Image
from PIL import ImageFilter
import torch 
from torch.utils.data import Dataset 
from torchvision.transforms import transforms


class FloodDataset(Dataset):

    def __init__(
            self, root_dir, 
            img_size=(256, 256), 
            transform: transforms.Compose=None, 
            augmentation=False
):
        self.transform: transforms.Compose = transform
        
        images_path = os.path.join(root_dir, "Image")
        images = []
        for file in os.listdir(images_path):
            file_path = os.path.join(images_path, file)
            image = Image.open(file_path).convert("RGB")
            image = image.resize(img_size)
            images.append(image)
        
        masks_dir = os.path.join(root_dir, "Mask")
        masks = []
        for file in os.listdir(masks_dir):
            file_path = os.path.join(masks_dir, file)
            mask = Image.open(file_path).convert("L")
            mask = mask.resize(img_size)
            masks.append(mask)

        self.images = images 
        self.masks = masks

        if augmentation:
            n = len(images)//2

            combined = list(zip(images, masks))
            np.random.shuffle(combined)
            augmented_images, augmented_masks = list(zip(*combined))
            augmented_images = list(augmented_images)
            augmented_masks = list(augmented_masks)

            for idx in range(0, len(augmented_images)):
                if idx < n:
                    image, mask = image_flipping(augmented_images[idx], 
                                                augmented_masks[idx],
                                                Image.Transpose.FLIP_LEFT_RIGHT)
                    augmented_images[idx] = image 
                    augmented_masks[idx] = mask 

                elif idx < 2*n:
                    image, mask = image_flipping(augmented_images[idx],
                                                augmented_masks[idx],
                                                Image.Transpose.FLIP_TOP_BOTTOM)
                    augmented_images[idx] = image 
                    augmented_masks[idx] = mask

                elif idx < 2*n:
                    image = gaussian_blur(augmented_images[idx])
                    augmented_images[idx] = image

                else:
                    image = elastic_deformation(augmented_images[idx], sigma=5, alpha=150)
                    augmented_images[idx] = image

            self.images += augmented_images
            self.masks += augmented_masks

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        mask = self.masks[idx]

        if self.transform != None:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask

def image_flipping(image: Image, mask: Image, flip_type):
    image = image.transpose(flip_type)
    mask = mask.transpose(flip_type)
    return image, mask

def gaussian_blur(image: Image, kernel_size=3):
    return image.filter(ImageFilter.GaussianBlur(kernel_size))

def elastic_deformation(image: Image, alpha: float = 50.0, sigma: float=5.0):
    return transforms.ElasticTransform(alpha=alpha, sigma=sigma)(image)


if __name__ == "__main__":

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.ConvertImageDtype(torch.double)
    ])

    dataset = FloodDataset(r"D:\Project2\Flood", (256, 256), transform)
    print(len(dataset))
    print(dataset[0][0].shape)
    print(dataset[0][0].dtype)
    print(dataset[0][1].shape)

    
