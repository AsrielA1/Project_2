import sys 
sys.path.append(r"D:\Semesters\HKV\Project 2 DS\ver5\model")

import os
import torch
from PIL import Image
from pathlib import Path
from model_2 import UNet
import torchvision.transforms as transforms
    

def predict(model_path: str, feature_fraction: int, src: str, dest: str):
    
    assert os.path.exists(src)
    assert os.path.exists(dest)
    assert os.path.isdir(src)
    assert os.path.isdir(dest)
    
    transform = transforms.Compose([
        transforms.Resize((128, 128)), 
        transforms.ToTensor(),
        transforms.ConvertImageDtype(torch.double)
    ])
    
    model = UNet(3, 1, feature_fraction).double()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    
    with torch.no_grad():
        for file in os.listdir(src):
            file_path = os.path.join(src, file)
            file_name = Path(file).stem
            img = Image.open(file_path).convert("RGB")
            img = transform(img).unsqueeze(0)
            
            mask = model(img)
            mask = torch.sigmoid(mask)
            mask = (mask >= 0.5).int()
            
            mask = mask.squeeze(0).squeeze(0).cpu().numpy() * 255
            mask = Image.fromarray(mask).convert("L")
            mask.save(os.path.join(dest, file_name + ".png"))
            
            
def calc_area(model_path: str, feature_fraction: int, src: str)->list[float]:
    
    assert os.path.exists(src)
    assert os.path.isdir(src)
    
    transform = transforms.Compose([
        transforms.Resize((128, 128)), 
        transforms.ToTensor(),
        transforms.ConvertImageDtype(torch.double)
    ])
    
    model = UNet(3, 1, feature_fraction).double()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    
    areas = []
    
    with torch.no_grad():
        for file in os.listdir(src):
            file_path = os.path.join(src, file)
            img = Image.open(file_path).convert("RGB")
            img = transform(img).unsqueeze(0)
            
            mask = model(img)
            mask = torch.sigmoid(mask)
            mask = (mask >= 0.5).int()
            
            mask = mask.squeeze(0).squeeze(0).cpu().numpy() * 255
            areas.append(mask[mask==255].sum())
            
    return areas
    
    
if __name__ == "__main__":
    areas = calc_area(r"weights/ver3.pth", 8, r"test_data/output_imgs")
    print(areas)