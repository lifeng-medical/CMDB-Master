import torch
import torch.nn as nn
import torch.nn.functional as F
import config
from CombMethod import Comb
from loss import SupConLoss
from mca import CrossTransformer_meta
from resnet import resnet50
class mymodel(nn.Module):
    def __init__(self):
        super(mymodel, self).__init__()
        self.features = resnet50(pretrained=True)
        self.img_p = nn.Sequential(nn.Linear(2048, 128),
                                   nn.BatchNorm1d(128),
                                   nn.ReLU())
        self.meta_p = nn.Sequential(nn.Linear(81, 128),
                                   nn.BatchNorm1d(128),
                                   nn.ReLU())
        self.classifer = nn.Linear(128, config.num_class)
        self.case_loss = SupConLoss()
        #self.fusion_meta = CrossTransformer_meta(x_dim=128, c_dim=128 * 2, depth=1, num_heads=8)
        self.fusion = CrossTransformer_meta(x_dim=128, c_dim=128, depth=1, num_heads=8)
    def forward(self, img, meta_data):
        img = self.features(img)

        feat_img = img.view(img.size(0), -1)
        feat_img = self.img_p(feat_img)
        case_img = F.normalize(feat_img, dim=1)

        feat_meta = self.meta_p(meta_data)
        case_meta = F.normalize(feat_meta, dim=1)
        case_pair = torch.cat([case_img, case_meta], dim=0)


        #feat = torch.cat([feat_img, feat_meta], dim=1)

        fusion1 = self.fusion(feat_meta, feat_img)
        fusion2 = self.fusion(feat_img, feat_meta)
        features = [fusion1, fusion2]
        JS_loss = self.js_divergence(fusion1, fusion2)
        out = fusion2 + fusion1
        out = self.classifer(out.view(img.size(0),-1))
        return out, case_pair, JS_loss, features

    def js_divergence(self, feature1, feature2):
        """
        计算两个特征的 Jensen-Shannon 散度
        :param feature1: Tensor, 特征1，尺寸为 [batch_size, feature_dim]
        :param feature2: Tensor, 特征2，尺寸为 [batch_size, feature_dim]
        :return: JS 散度
        """
        # 计算概率分布
        prob1 = F.softmax(feature1, dim=1)
        prob2 = F.softmax(feature2, dim=1)

        # 计算中间分布
        mean_prob = 0.5 * (prob1 + prob2)

        # 计算 JS 散度
        kl1 = F.kl_div(prob1.log(), mean_prob, reduction='batchmean')
        kl2 = F.kl_div(prob2.log(), mean_prob, reduction='batchmean')
        js_loss = 0.5 * (kl1 + kl2)
        return js_loss


class MetaNet(nn.Module):
    """
    Implementing the MetaNet approach
    Fusing Metadata and Dermoscopy Images for Skin Disease Diagnosis - https://ieeexplore.ieee.org/document/9098645
    """
    def __init__(self, input_dim, comb_dim):
        super(MetaNet, self).__init__()
        self.metanet = nn.Sequential(
            nn.Conv2d(input_dim, 256, 1),
            nn.ReLU(),
            nn.Conv2d(256, comb_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, feat_maps, metadata):
        feat_maps = torch.unsqueeze(feat_maps, -1)
        feat_maps = torch.unsqueeze(feat_maps, -1)

        metadata = torch.unsqueeze(metadata, -1)
        metadata = torch.unsqueeze(metadata, -1)
        #将原元数据映射到与图像相同的通道数
        metadata = self.metanet(metadata)
        x = metadata * feat_maps
        return x
class Mlp_fusion(nn.Module):
    # two mlp, fc-relu-drop-fc-relu-drop
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.1):
        super().__init__()

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

        self.meta_fc = nn.Sequential(nn.Linear(in_features, hidden_features),
                                     nn.ReLU(),
                                     nn.Linear(hidden_features, out_features),
                                     nn.Sigmoid())
    def forward(self, x, meta):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        meta = self.meta_fc(meta)
        x = meta * x
        x = self.drop(x)
        return x
if __name__ == '__main__':
    img = torch.rand([32, 3, 224, 224])
    meta = torch.rand([32, 81])
    model = mymodel()
    out, con_loss = model(img, meta)
    print(con_loss)

