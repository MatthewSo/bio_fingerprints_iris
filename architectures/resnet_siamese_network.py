import torch
import torch.nn as nn
from torchvision import models, transforms

class SiameseNetwork18(nn.Module):
    def __init__(self, embedding_dim=128):
        super(SiameseNetwork18, self).__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.embedding = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward_once(self, input):
        x = self.backbone(input)
        x = self.embedding(x)
        return x

    def forward(self, input1, input2):
        x1 = self.forward_once(input1)
        x2 = self.forward_once(input2)
        return x1, x2

    def predict(self, input1, input2, threshold=0.5):
        self.eval()
        with torch.no_grad():
            output1, output2 = self.forward(input1, input2)
            distance = nn.functional.pairwise_distance(output1, output2)
            is_same_person = distance.item() < threshold
        return is_same_person, distance.item()

    def freeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

class SiameseNetwork50(nn.Module):
    def __init__(self, embedding_dim=128):
        super(SiameseNetwork50, self).__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.embedding = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward_once(self, input):
        x = self.backbone(input)
        x = self.embedding(x)
        return x

    def forward(self, input1, input2):
        x1 = self.forward_once(input1)
        x2 = self.forward_once(input2)
        return x1, x2

    def predict(self, input1, input2, threshold=0.5):
        self.eval()
        with torch.no_grad():
            output1, output2 = self.forward(input1, input2)
            distance = nn.functional.pairwise_distance(output1, output2)
            is_same_person = distance.item() < threshold
        return is_same_person, distance.item()

    def freeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_base_model(self):
        for param in self.backbone.parameters():
            param.requires_grad = True


class BaseDualSiameseNetwork(nn.Module):
    def __init__(self, first_embedding_model, second_embedding_model, add_head=False):
        super(BaseDualSiameseNetwork, self).__init__()
        self.first_embedding_model = first_embedding_model
        self.second_embedding_model = second_embedding_model

        if add_head:
            dummy_input = torch.randn(1, *first_embedding_model[0].in_features)  # Adjust to match input
            output_size = first_embedding_model(dummy_input).shape[1]  # Get the output size

            self.first_head = nn.Linear(output_size, output_size)
            self.second_head = nn.Linear(output_size, output_size)

            nn.init.eye_(self.first_head.weight)
            nn.init.constant_(self.first_head.bias, 0)
            nn.init.eye_(self.second_head.weight)
            nn.init.constant_(self.second_head.bias, 0)

        else:
            self.first_head = nn.Identity()
            self.second_head = nn.Identity()

    def forward(self, input1, input2):
        x1 = self.first_embedding_model(input1)
        x1 = self.first_head(x1)
        x2 = self.second_embedding_model(input2)
        x2 = self.second_head(x2)

        return x1, x2

    def predict(self, input1, input2, threshold=0.5):
        self.eval()
        with torch.no_grad():
            output1, output2 = self.forward(input1, input2)
            distance = nn.functional.pairwise_distance(output1, output2)
            is_same_person = distance.item() < threshold
        return is_same_person, distance.item()

    def freeze_base_models(self):
        for param in self.first_embedding_model.parameters():
            param.requires_grad = False
        for param in self.second_embedding_model.parameters():
            param.requires_grad = False

    def unfreeze_base_models(self):
        for param in self.first_embedding_model.parameters():
            param.requires_grad = True
        for param in self.second_embedding_model.parameters():
            param.requires_grad = True


class DualSiameseNetwork18(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=True):
        super(DualSiameseNetwork18, self).__init__()
        self.backbone_1 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        num_features = self.backbone_1.fc.in_features
        self.backbone_1.fc = nn.Identity()
        self.embedding_1 = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, embedding_dim),
            nn.ReLU(inplace=True)
        )
        self.model_1 = nn.Sequential(self.backbone_1, self.embedding_1)

        self.backbone_2 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        num_features = self.backbone_2.fc.in_features
        self.backbone_2.fc = nn.Identity()
        self.embedding_2 = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, embedding_dim),
            nn.ReLU(inplace=True)
        )
        self.model_2 = nn.Sequential(self.backbone_2, self.embedding_2)

        self.dual_siamese_network = BaseDualSiameseNetwork(self.model_1, self.model_2)

    def forward(self, input1, input2):
        return self.dual_siamese_network(input1, input2)

    def predict(self, input1, input2, threshold=0.5):
        return self.dual_siamese_network.predict(input1, input2, threshold)

    def freeze_base_models(self):
        for param in self.backbone_2.parameters():
            param.requires_grad = False
        for param in self.backbone_1.parameters():
            param.requires_grad = False

    def unfreeze_base_models(self):
        for param in self.backbone_2.parameters():
            param.requires_grad = True
        for param in self.backbone_1.parameters():
            param.requires_grad = True


class DualSiameseNetwork50(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=True):
        super(DualSiameseNetwork50, self).__init__()
        self.backbone_1 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        num_features = self.backbone_1.fc.in_features
        self.backbone_1.fc = nn.Identity()
        self.embedding_1 = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, num_features),
            nn.Linear(num_features, embedding_dim),
            nn.ReLU(inplace=True)
        )
        self.model_1 = nn.Sequential(self.backbone_1, self.embedding_1)

        self.backbone_2 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        num_features = self.backbone_2.fc.in_features
        self.backbone_2.fc = nn.Identity()
        self.embedding_2 = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Linear(num_features, num_features),
            nn.Linear(num_features, embedding_dim),
            nn.ReLU(inplace=True)
        )
        self.model_2 = nn.Sequential(self.backbone_2, self.embedding_2)

        self.dual_siamese_network = BaseDualSiameseNetwork(self.model_1, self.model_2)

    def forward(self, input1, input2):
        return self.dual_siamese_network(input1, input2)

    def predict(self, input1, input2, threshold=0.5):
        return self.dual_siamese_network.predict(input1, input2, threshold)

    def freeze_base_models(self):
        for param in self.backbone_2.parameters():
            param.requires_grad = False
        for param in self.backbone_1.parameters():
            param.requires_grad = False

    def unfreeze_base_models(self):
        for param in self.backbone_2.parameters():
            param.requires_grad = True
        for param in self.backbone_1.parameters():
            param.requires_grad = True

class PretrainedResnetDualSiameseNetwork(nn.Module):
    def __init__(self, embedding_dim=128):
        super(PretrainedResnetDualSiameseNetwork, self).__init__()
        iris_model_path = "/home/mattso/fingerprint_iris/irisSelfSupervised_SiameseNetwork50_bs32_lr0.0005_ed1024_m1.0/siamese_network_epoch_99.pth"
        fingerprint_model_path = "/home/mattso/fingerprint_iris/fingerprintEmbedding_SiameseNetwork50_bs32_lr0.0005_ed1024_m1.0/siamese_network_epoch_36_batch_0.pth"

        iris_model = SiameseNetwork50(embedding_dim=embedding_dim)

        checkpoint = torch.load(iris_model_path)
        iris_model.load_state_dict(checkpoint['model_state_dict'])

        fingerprint_model = SiameseNetwork50(embedding_dim=embedding_dim)
        checkpoint = torch.load(fingerprint_model_path)
        fingerprint_model.load_state_dict(checkpoint['model_state_dict'])

        self.relu = nn.ReLU(inplace=True)
        self.fc1 = nn.Linear(embedding_dim, embedding_dim)
        self.fc2 = nn.Linear(embedding_dim, embedding_dim)
        self.fc3 = nn.Linear(embedding_dim, embedding_dim)
        self.fc4 = nn.Linear(embedding_dim, embedding_dim)
        self.fc5 = nn.Linear(embedding_dim, embedding_dim)

        self.iris_model = iris_model
        self.fingerprint_model = fingerprint_model

        self.freeze_base_models()

    def forward(self, iris_img, fingerprint_img):
        iris_embedding = self.iris_model.forward_once(iris_img)
        fingerprint_embedding = self.fingerprint_model.forward_once(fingerprint_img)

        iris_embedding = self.fc1(iris_embedding)
        iris_embedding = self.relu(iris_embedding)
        iris_embedding = self.fc2(iris_embedding)
        iris_embedding = self.relu(iris_embedding)
        iris_embedding = self.fc3(iris_embedding)
        iris_embedding = self.relu(iris_embedding)
        iris_embedding = self.fc4(iris_embedding)
        iris_embedding = self.relu(iris_embedding)
        iris_embedding = self.fc5(iris_embedding)

        fingerprint_embedding = self.fc1(fingerprint_embedding)
        fingerprint_embedding = self.relu(fingerprint_embedding)
        fingerprint_embedding = self.fc2(fingerprint_embedding)
        fingerprint_embedding = self.relu(fingerprint_embedding)
        fingerprint_embedding = self.fc3(fingerprint_embedding)
        fingerprint_embedding = self.relu(fingerprint_embedding)
        fingerprint_embedding = self.fc4(fingerprint_embedding)
        fingerprint_embedding = self.relu(fingerprint_embedding)
        fingerprint_embedding = self.fc5(fingerprint_embedding)

        return iris_embedding, fingerprint_embedding

    def predict(self, iris_img, fingerprint_img, threshold=0.5):
        self.eval()
        with torch.no_grad():
            iris_embedding, fingerprint_embedding = self.forward(iris_img, fingerprint_img)
            distance = nn.functional.pairwise_distance(iris_embedding, fingerprint_embedding)
            is_same_person = distance.item() < threshold
        return is_same_person, distance.item()

    def freeze_base_models(self):
        self.iris_model.freeze_base_model()
        self.fingerprint_model.freeze_base_model()

    def unfreeze_base_models(self):
        self.iris_model.unfreeze_base_model()
        self.fingerprint_model.unfreeze_base_model()
