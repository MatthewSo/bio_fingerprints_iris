import os

import torch.multiprocessing as mp

from architectures.resnet_siamese_network import DualSiameseNetwork50, SiameseNetwork50
from architectures.transformer_siamese_network import SiameseNetworkViT, BigSiameseNetworkViT, \
    BigSiameseNetworkViTDropout
from constants.constants import TRAINING_IDS, VALIDATION_IDS, TEST_IDS
from loading.find_files import get_iris_id_file_map, get_fingerprint_id_file_map, split_ids
from loading.fingerprint_iris_file_manager import FingerprintIrisFileManager
from log.log_output import log_output, setup_log_output
from train.ddp_siamese_network_training import train_siamese_network
from train.training_id import create_training_id
import argparse

mp.set_start_method('spawn', force=True)

if __name__ == "__main__":
    argparse = argparse.ArgumentParser()
    argparse.add_argument("--gpu_ids", type=int, nargs="+", default=[5,6])
    argparse.add_argument("--use_standardized_ids", action="store_true")
    args = argparse.parse_args()

    num_epochs = 40
    batch_size = 16
    learning_rate = 0.0003
    embedding_dim = 1024
    margin = 1.0
    #model_generator = SiameseNetworkViT
    model_generator = BigSiameseNetworkViTDropout

    id_for_training_session = create_training_id(model_generator, batch_size, learning_rate, embedding_dim, margin, "irisEmbedding")
    os.makedirs(id_for_training_session, exist_ok=True)
    os.makedirs(f"{id_for_training_session}/tensorboard", exist_ok=True)

    setup_log_output(f"{id_for_training_session}/log.txt")

    person_id_iris_map = get_iris_id_file_map()
    person_id_fingerprint_map = get_fingerprint_id_file_map()
    shared_ids = set(person_id_iris_map.keys()) & set(person_id_fingerprint_map.keys())
    fingerprint_iris_file_manager = FingerprintIrisFileManager()

    train_ids, val_ids, test_ids = split_ids(shared_ids, val_ratio=0.1, test_ratio=0.1, random_seed=42)

    if args.use_standardized_ids:
        log_output("Using standardized IDs")
        train_ids = TRAINING_IDS
        val_ids = VALIDATION_IDS
        test_ids = TEST_IDS

    train_pairs = fingerprint_iris_file_manager.get_equalized_iris_exclusive_pairs(train_ids)
    val_pairs = fingerprint_iris_file_manager.get_equalized_iris_exclusive_pairs(val_ids)
    test_pairs = fingerprint_iris_file_manager.get_equalized_iris_exclusive_pairs(test_ids)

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
        gpu_ids=args.gpu_ids,
        id_for_training_session=id_for_training_session,
    )

