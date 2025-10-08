import os

import torch.multiprocessing as mp

from architectures.resnet_siamese_network import DualSiameseNetwork50, SiameseNetwork50
from architectures.transformer_siamese_network import SiameseNetworkViT
from constants.constants import TRAINING_IDS, VALIDATION_IDS, TEST_IDS
from loading.find_files import get_iris_id_file_map, get_fingerprint_id_file_map, split_ids
from loading.fingerprint_iris_file_manager import FingerprintIrisFileManager
from log.log_output import log_output, setup_log_output
from train.ddp_siamese_network_training import train_siamese_network
from train.training_id import create_training_id
import torch
import torch.nn as nn
import torchvision.models as models

mp.set_start_method('spawn', force=True)
class PretrainedCombinedDualSiameseNetwork(nn.Module):
    def __init__(self, embedding_dim=128):
        super(PretrainedCombinedDualSiameseNetwork, self).__init__()
        iris_model_path = "/home/mattso/fingerprint_iris/irisEmbedding_SiameseNetwork50_bs16_lr0.0003_ed128_m1.0/siamese_network_epoch_36.pth"
        fingerprint_model_path = "/home/mattso/fingerprint_iris/fingerprintEmbedding_SiameseNetworkViT_bs16_lr5e-05_ed128_m1.0/siamese_network_epoch_2_batch_0.pth"

        iris_model = SiameseNetwork50(embedding_dim=embedding_dim)

        checkpoint = torch.load(iris_model_path)
        iris_model.load_state_dict(checkpoint['model_state_dict'])

        fingerprint_model = SiameseNetworkViT(embedding_dim=embedding_dim)
        checkpoint = torch.load(fingerprint_model_path)
        fingerprint_model.load_state_dict(checkpoint['model_state_dict'])

        self.iris_model = iris_model
        self.fingerprint_model = fingerprint_model

        self.iris_fc1 = nn.Linear(embedding_dim, 512)
        self.iris_fc2 = nn.Linear(512, 1024)
        self.iris_fc3 = nn.Linear(1024, 1024)
        self.iris_fc4 = nn.Linear(1024, 1024)
        self.iris_fc5 = nn.Linear(1024, embedding_dim)

        self.fingerprint_fc1 = nn.Linear(embedding_dim, 512)
        self.fingerprint_fc2 = nn.Linear(512, 1024)
        self.fingerprint_fc3 = nn.Linear(1024, 1024)
        self.fingerprint_fc4 = nn.Linear(1024, 1024)
        self.fingerprint_fc5 = nn.Linear(1024, embedding_dim)

        self.freeze_base_models()

    def forward(self, iris_img, fingerprint_img):
        iris_embedding = self.iris_model.forward_once(iris_img)
        fingerprint_embedding = self.fingerprint_model.forward_once(fingerprint_img)

        iris_embedding = self.iris_fc1(iris_embedding)
        iris_embedding = self.iris_fc2(iris_embedding)
        iris_embedding = self.iris_fc3(iris_embedding)
        iris_embedding = self.iris_fc4(iris_embedding)
        iris_embedding = self.iris_fc5(iris_embedding)

        fingerprint_embedding = self.fingerprint_fc1(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc2(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc3(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc4(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc5(fingerprint_embedding)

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

class BigPretrainedCombinedDualSiameseNetwork(nn.Module):
    def __init__(self, embedding_dim=128):
        super(BigPretrainedCombinedDualSiameseNetwork, self).__init__()
        iris_model_path = "/home/mattso/fingerprint_iris/irisEmbedding_SiameseNetwork50_bs16_lr0.0003_ed128_m1.0/siamese_network_epoch_36.pth"
        fingerprint_model_path = "/home/mattso/fingerprint_iris/fingerprintEmbedding_SiameseNetwork50_bs16_lr5e-05_ed128_m1.0/siamese_network_epoch_3_batch_60000.pth"

        iris_model = SiameseNetwork50(embedding_dim=embedding_dim)

        checkpoint = torch.load(iris_model_path)
        iris_model.load_state_dict(checkpoint['model_state_dict'])

        fingerprint_model = SiameseNetwork50(embedding_dim=embedding_dim)
        checkpoint = torch.load(fingerprint_model_path)
        fingerprint_model.load_state_dict(checkpoint['model_state_dict'])

        self.iris_model = iris_model
        self.fingerprint_model = fingerprint_model

        self.iris_fc1 = nn.Linear(embedding_dim, 512)
        self.iris_fc2 = nn.Linear(512, 1024)
        self.iris_fc3 = nn.Linear(1024, 2048)
        self.iris_fc4 = nn.Linear(2048, 4096)
        self.iris_fc5 = nn.Linear(4096, 8192)
        self.iris_fc6 = nn.Linear(8192, 8192)
        self.iris_fc7 = nn.Linear(8192, embedding_dim)


        self.fingerprint_fc1 = nn.Linear(embedding_dim, 512)
        self.fingerprint_fc2 = nn.Linear(512, 1024)
        self.fingerprint_fc3 = nn.Linear(1024, 2048)
        self.fingerprint_fc4 = nn.Linear(2048, 4096)
        self.fingerprint_fc5 = nn.Linear(4096, 8192)
        self.fingerprint_fc6 = nn.Linear(8192, 8192)
        self.fingerprint_fc7 = nn.Linear(8192, embedding_dim)

        self.freeze_base_models()

    def forward(self, iris_img, fingerprint_img):
        iris_embedding = self.iris_model.forward_once(iris_img)
        fingerprint_embedding = self.fingerprint_model.forward_once(fingerprint_img)

        iris_embedding = self.iris_fc1(iris_embedding)
        iris_embedding = self.iris_fc2(iris_embedding)
        iris_embedding = self.iris_fc3(iris_embedding)
        iris_embedding = self.iris_fc4(iris_embedding)
        iris_embedding = self.iris_fc5(iris_embedding)
        iris_embedding = self.iris_fc6(iris_embedding)
        iris_embedding = self.iris_fc7(iris_embedding)

        fingerprint_embedding = self.fingerprint_fc1(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc2(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc3(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc4(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc5(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc6(fingerprint_embedding)
        fingerprint_embedding = self.fingerprint_fc7(fingerprint_embedding)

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
if __name__ == "__main__":
    num_epochs = 10
    batch_size = 15
    learning_rate = 0.0005
    embedding_dim = 128
    margin = 1.0
    model_generator = BigPretrainedCombinedDualSiameseNetwork

    id_for_training_session = create_training_id(model_generator, batch_size, learning_rate, embedding_dim, margin, "fingerprintIrisEmbedding")
    os.makedirs(id_for_training_session, exist_ok=True)

    setup_log_output(f"{id_for_training_session}/log.txt")

    person_id_iris_map = get_iris_id_file_map()
    person_id_fingerprint_map = get_fingerprint_id_file_map()
    shared_ids = set(person_id_iris_map.keys()) & set(person_id_fingerprint_map.keys())
    fingerprint_iris_file_manager = FingerprintIrisFileManager()

    train_ids, val_ids, test_ids = split_ids(shared_ids, val_ratio=0.1, test_ratio=0.1, random_seed=42)

    if True:
        log_output("Using standardized IDs")
        train_ids = TRAINING_IDS
        val_ids = VALIDATION_IDS
        test_ids = TEST_IDS

    log_output(f"Training IDs: {train_ids}")
    log_output(f"Validation IDs: {val_ids}")
    log_output(f"Test IDs: {test_ids}")

    train_pairs = fingerprint_iris_file_manager.get_equalized_fingerprint_iris_pairs(train_ids)
    val_pairs = fingerprint_iris_file_manager.get_equalized_fingerprint_iris_pairs(val_ids)
    test_pairs = fingerprint_iris_file_manager.get_equalized_fingerprint_iris_pairs(test_ids)

    train_siamese_network(
        model_generator=model_generator,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        test_pairs=test_pairs,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        embedding_dim=embedding_dim,
        margin=margin,
        id_for_training_session=id_for_training_session,
        gpu_ids=[5,6],
    )

