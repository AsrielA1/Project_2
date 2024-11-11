import sys 
sys.path.append(r"D:\Semesters\HKV\Project 2 DS\ver5\model")
sys.path.append(r"D:\Semesters\HKV\Project 2 DS\ver5\dataset")

import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import DataLoader, random_split

from dataset import FloodDataset
from model_2 import UNet

from timeit import default_timer as timer

from tools import calc_IOU
from sklearn.metrics import f1_score, precision_score, recall_score
import pandas as pd


# Hyperparameters
EPOCHS = 1
LEARNING_RATE = 0.0001
BATCH_SIZE = 64

CHECKPOINT = 20

IMG_SIZE = (128, 128)

# Load dataset 
transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.ConvertImageDtype(torch.double)
    ])

dataset = FloodDataset(r"D:\Datasets\Images\Flood Area", 
                       img_size=IMG_SIZE, 
                       transform=transform, 
                       augmentation=True)

train_set, test_set = random_split(dataset, [0.8, 0.2])
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)

# Load model
model = UNet(3, 1, 16, 0.5, "kaiming_u").double()

# Loss and optimizer
loss_func = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)

# Evaluations
train_losses = []
test_losses = []
f1_scores = []
precision_scores = []
recall_scores = []
IOU_scores = []


# Train and eval
start = timer()
for epoch in range(EPOCHS):
    
    train_loss = 0.0

    # Train
    model.train()
    for images, labels in train_loader:
        
        outputs = model(images)

        loss = loss_func(outputs, labels)
        train_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    avg_train_loss = train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # Eval
    model.eval()
    with torch.no_grad():

        test_loss = 0.0
        all_outputs = []
        all_labels = []

        for images, labels in test_loader:
            outputs = model(images)

            loss = loss_func(outputs, labels)
            test_loss += loss.item()

            outputs = torch.sigmoid(outputs)

            outputs = (outputs >= 0.5).int()
            labels = (labels >= 0.5).int()

            all_outputs.extend(outputs.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())

        all_outputs = np.array(all_outputs)
        all_labels = np.array(all_labels)

        # Đánh giá bằng các giá trị
        f1 = f1_score(all_labels, all_outputs, zero_division=0)
        precision = precision_score(all_labels, all_outputs, zero_division=0)
        recall = recall_score(all_labels, all_outputs, zero_division=0)
        iou = calc_IOU(all_labels, all_outputs)

        # Thêm kết quả vào danh sách
        f1_scores.append(f1)
        precision_scores.append(precision)
        recall_scores.append(recall)
        IOU_scores.append(iou)

        # Tính toán độ lỗi kiểm thử
        avg_test_loss = test_loss / len(test_loader)
        test_losses.append(avg_test_loss)

        
        # Lưu checkpoints
        if (epoch + 1) % CHECKPOINT == 0:
            torch.save(model.state_dict(), rF"weights\checkpoints\epoch_{epoch+1}.pth")
            results = {
                "Train losses": train_losses,
                "Test losses": test_losses,
                "F1": f1_scores,
                "Precision": precision_scores,
                "Recall": recall_scores,
                "IOU": IOU_scores
            }
            results = pd.DataFrame(results)
            results.to_csv(rf"results\checkpoints\checkpoint.csv", index=False)

    print("Epoch: {}/{}".format(epoch + 1, EPOCHS))
    print("Train loss: {:.2f}\tTest loss: {:.2f}".format(avg_train_loss, avg_test_loss))
    print("F1 score: {:.2f}\tPrecision: {:.2f}\tRecall: {:.2f}\tIoU: {:.2f}\n".format(f1, precision, recall, iou))

end = timer()
print("Huấn luyện hoàn tất trong: {}m".format((end - start) // 60))

torch.save(model.state_dict(), r"weights\unet_model.pth")

# Lưu kết quả vào .csv để có thể trực quan kết quả
results = {
    "Train losses": train_losses,
    "Test losses": test_losses,
    "F1": f1_scores,
    "Precision": precision_scores,
    "Recall": recall_scores,
    "IOU": IOU_scores
}
results = pd.DataFrame(results)
results.to_csv(r"results\results.csv", index=False)


