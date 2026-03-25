import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA


import os
import pandas as pd
import torch.utils.data
from torch.nn import DataParallel
from loader import get_loader
from Mymodel import mymodel

import config

#first commit try
resume = config.resume
start_epoch = 1

assert torch.cuda.is_available()
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = torch.device("cuda")
# 读取数据集
train_data_loader, test_data_loader = get_loader()
# 定义模型
net = mymodel()

#加载模型
if resume:
    ckpt = torch.load(resume)
    net.load_state_dict(ckpt['net_state_dict'])
    start_epoch = ckpt['epoch'] + 1

print("res-meta")
net = net.cuda()
net = DataParallel(net)
acc = []
best_acc = 0
data = pd.DataFrame()
for step, (img, label, metadata, img_id) in enumerate(train_data_loader):
    img0 = img.to(device)
    classlabel1 = label.to(device)
    metadata_batch = metadata.cuda()
    metadata_batch = metadata_batch.float()
    batch_size = img.size(0)
    y_pred_cat, case_pair, KS_loss, features = net(img0, metadata_batch)
    features = [tensor.cpu().detach().numpy() for tensor in features]
    img_feat = features[0]
    meta_feat = features[1]

    # plt.figure(figsize=(10, 6))
    # sns.heatmap(img_feat, cmap="viridis")
    # plt.title(f"Image Bais Heatmap")
    # plt.axis('off')
    # # plt.xlabel('Feature Dimension')
    # # plt.ylabel('Sample Index')
    # plt.show()
    plt.figure(figsize=(10, 6))
    sns.heatmap(img_feat, cmap="viridis")
    plt.title(f"De-Baised Image Feature Heatmap")
    plt.xlabel('Feature Dimension')
    plt.ylabel('Sample Index')
    plt.axis('off')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.heatmap(meta_feat, cmap="viridis")
    plt.title(f"De-Baised Metadata Feature Heatmap")
    plt.xlabel('Feature Dimension')
    plt.ylabel('Sample Index')
    plt.axis('off')
    plt.show()

    # 2. 降维可视化
    pca = PCA(n_components=2)
    feat_meta = features[0]
    feat_img = features[1]
    feat_reshaped_meta = feat_meta.reshape(-1, feat_meta.shape[-1])  # 展平为 (32*128,)
    reduced_feat_meta = pca.fit_transform(feat_reshaped_meta)
    plt.scatter(reduced_feat_meta[:, 0], reduced_feat_meta[:, 1], label=f"Metadata Feature", alpha=0.6)

    feat_reshaped_img = feat_img.reshape(-1, feat_img.shape[-1])  # 展平为 (32*128,)
    reduced_feat_img = pca.fit_transform(feat_reshaped_img)
    plt.scatter(reduced_feat_img[:, 0], reduced_feat_img[:, 1], label=f"Image Feature", alpha=0.6)

    plt.title("Feature Distribution (PCA Reduced)")
    plt.legend()
    plt.show()

    # # 3. 每列均值的分布直方图
    # for i, feat in enumerate(features):
    #     mean_values = np.mean(feat, axis=0)
    #     plt.hist(mean_values, bins=30, alpha=0.6, label=f"Feature Set {i + 1}")
    # plt.title("Mean Distribution of Features")
    # plt.legend()
    # plt.show()
    break