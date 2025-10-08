import os

import torch.multiprocessing as mp

from architectures.resnet_siamese_network import DualSiameseNetwork50, PretrainedResnetDualSiameseNetwork
from constants.constants import TRAINING_IDS, VALIDATION_IDS, TEST_IDS
from loading.find_files import get_iris_id_file_map, get_fingerprint_id_file_map, split_ids
from loading.fingerprint_iris_file_manager import FingerprintIrisFileManager
from log.log_output import log_output, setup_log_output
from train.ddp_siamese_network_training import train_siamese_network
from train.training_id import create_training_id

mp.set_start_method('spawn', force=True)

if __name__ == "__main__":
    num_epochs = 10
    batch_size = 50
    learning_rate = 0.0005
    embedding_dim = 1024
    margin = 1.0
    model_generator = PretrainedResnetDualSiameseNetwork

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
        gpu_ids=[3],
    )

