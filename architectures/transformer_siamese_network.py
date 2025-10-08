import torch
import torch.nn as nn
import torchvision.models as models

class SiameseNetworkViT(nn.Module):
    def __init__(self, embedding_dim=128):
        super(SiameseNetworkViT, self).__init__()
        self.backbone = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)

        num_features = self.backbone.heads.head.in_features

        self.backbone.heads.head = nn.Identity()

        self.embedding = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, embedding_dim),
            nn.ReLU(inplace=True)
        )

    def forward_once(self, x):
        x = self.backbone(x)
        x = self.embedding(x)
        return x

    def forward(self, x1, x2):
        out1 = self.forward_once(x1)
        out2 = self.forward_once(x2)
        return out1, out2

    def predict(self, x1, x2, threshold=0.5):
        self.eval()
        with torch.no_grad():
            out1, out2 = self.forward(x1, x2)
            distance = nn.functional.pairwise_distance(out1, out2)
            is_same = distance.item() < threshold
        return is_same, distance.item()

    def freeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

class BigSiameseNetworkViT(nn.Module):
    def __init__(self, embedding_dim=128):
        super(BigSiameseNetworkViT, self).__init__()
        self.backbone = models.vit_l_32(weights=models.ViT_L_32_Weights.IMAGENET1K_V1)

        num_features = self.backbone.heads.head.in_features

        self.backbone.heads.head = nn.Identity()

        self.embedding = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, embedding_dim),
            nn.ReLU(inplace=True)
        )

    def forward_once(self, x):
        x = self.backbone(x)
        x = self.embedding(x)
        return x

    def forward(self, x1, x2):
        out1 = self.forward_once(x1)
        out2 = self.forward_once(x2)
        return out1, out2

    def predict(self, x1, x2, threshold=0.5):
        self.eval()
        with torch.no_grad():
            out1, out2 = self.forward(x1, x2)
            distance = nn.functional.pairwise_distance(out1, out2)
            is_same = distance.item() < threshold
        return is_same, distance.item()

    def freeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

class BigSiameseNetworkViTDropout(nn.Module):
    def __init__(self, embedding_dim=128):
        super(BigSiameseNetworkViTDropout, self).__init__()
        self.backbone = models.vit_l_32(weights=models.ViT_L_32_Weights.IMAGENET1K_V1)

        num_features = self.backbone.heads.head.in_features

        self.backbone.heads.head = nn.Identity()

        self.dropout = nn.Dropout(0.1)

        self.embedding = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, embedding_dim),
            nn.ReLU(inplace=True)
        )

    def forward_once(self, x):
        x = self.backbone(x)
        x = self.dropout(x)
        x = self.embedding(x)
        return x

    def forward(self, x1, x2):
        out1 = self.forward_once(x1)
        out2 = self.forward_once(x2)
        return out1, out2

    def predict(self, x1, x2, threshold=0.5):
        self.eval()
        with torch.no_grad():
            out1, out2 = self.forward(x1, x2)
            distance = nn.functional.pairwise_distance(out1, out2)
            is_same = distance.item() < threshold
        return is_same, distance.item()

    def freeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
