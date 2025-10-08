import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import os
import random
import numpy as np
import torch.distributed as dist
import torch.multiprocessing as mp

from architectures.constrastive_loss import ContrastiveLoss
from architectures.resnet_siamese_network import  DualSiameseNetwork50
from evaluation.evaluate import evaluate, evaluate_single_image
from loading.datasets import LazyFingerprintIrisDataset, LazyImagePairDataset, SquishedSideBySideDataset, \
    LazySquishedSideBySideDataset
from log.log_output import log_output, setup_log_output
from train.training_id import create_training_id
from transforms.image_transforms import training_transform, testing_transform
from torch.utils.tensorboard import SummaryWriter

def train_worker(rank, gpu_ids, world_size, model_constructor, id_for_training_session, num_epochs, batch_size, learning_rate, embedding_dim, margin, train_pairs, val_pairs, test_pairs, checkpoint_path=None):
    dist.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)

    gpu_id = gpu_ids[rank]
    torch.cuda.set_device(gpu_id)
    device = torch.device(f'cuda:{gpu_id}')

    log_output(f"Process rank {rank}/{world_size}, using device: {device}")

    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)
    random.seed(42 + rank)

    if rank == 0:
        log_output("Loading data mappings...")
        writer = SummaryWriter(log_dir=f"{id_for_training_session}/tensorboard")


    squished_train_dataset = LazySquishedSideBySideDataset(train_pairs, transform_image_1=training_transform, transform_image_2=training_transform)
    squished_val_dataset = LazySquishedSideBySideDataset(val_pairs, transform_image_1=testing_transform, transform_image_2=testing_transform)
    squished_test_dataset = LazySquishedSideBySideDataset(test_pairs, transform_image_1=testing_transform, transform_image_2=testing_transform)

    train_sampler = DistributedSampler(squished_train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(squished_val_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    test_sampler = DistributedSampler(squished_test_dataset, num_replicas=world_size, rank=rank)

    train_loader = DataLoader(squished_train_dataset, batch_size=batch_size, sampler=train_sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(squished_val_dataset, batch_size=batch_size, sampler=val_sampler, num_workers=4, pin_memory=True)
    test_loader = DataLoader(squished_test_dataset, batch_size=batch_size, sampler=test_sampler, num_workers=4, pin_memory=True)

    model = model_constructor(embedding_dim=embedding_dim).to(device)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[gpu_id], output_device=gpu_id)

    criterion = nn.BCELoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    start_epoch = 0

    if checkpoint_path is not None:
        if rank == 0:
            log_output(f"Loading checkpoint from {checkpoint_path}")
        map_location = {'cuda:%d' % 0: 'cuda:%d' % rank}
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

    for epoch in range(start_epoch, num_epochs):

        model.train()
        running_loss = 0.0

        train_sampler.set_epoch(epoch)

        if rank == 0:
            log_output(f"Starting Epoch [{epoch+1}/{num_epochs}]")

        i = 0
        for image, label, _, _ in train_loader:
            model.train()
            image, label = image.to(device), label.to(device)

            optimizer.zero_grad()
            output = model(image)
            label = label.unsqueeze(1).float()
            loss = criterion(output, label)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += loss.item()

            if i % 100 == 0 and rank == 0:
                global_step = epoch * len(train_loader) + i
                log_output(f"Epoch [{epoch+1}/{num_epochs}], Batch [{i}/{len(train_loader)}], Loss: {loss.item()}")
                writer.add_scalar(f'Loss/train - GPU:{rank}', loss.item(), global_step)
            if i % 10000 == 0:
                val_loss, val_accuracy = evaluate_single_image(model, val_loader, criterion, device, threshold=0.5, max_batches=10)
                log_output(f"Rank {rank} - Epoch [{epoch+1}/{num_epochs}], Batch [{i}/{len(train_loader)}], Validation Loss: {val_loss}, Accuracy: {val_accuracy:.4f}")
                train_loss, train_accuracy = evaluate_single_image(model, train_loader, criterion, device, threshold=0.5, max_batches=10)
                log_output(f"Rank {rank} - Epoch [{epoch+1}/{num_epochs}], Batch [{i}/{len(train_loader)}], Training Loss: {train_loss}, Accuracy: {train_accuracy:.4f}")

                # Log to TensorBoard
                global_step = epoch * len(train_loader) + i
                if rank == 0:
                    writer.add_scalar(f'Avg Loss/train - GPU:{rank}', train_loss, global_step)
                    writer.add_scalar(f'Avg Accuracy/train - GPU:{rank}', train_accuracy, global_step)
                    writer.add_scalar(f'Avg Loss/val - GPU:{rank}', val_loss, global_step)
                    writer.add_scalar(f'Avg Accuracy/val - GPU:{rank}', val_accuracy, global_step)
                    writer.add_scalar(f'Learning Rate - GPU:{rank}', scheduler.get_last_lr()[0], global_step)

                    writer.add_scalar(f'Avg Loss/validation Epoch:{epoch} - GPU:{rank}', val_loss, i)
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict()
                }
                torch.save(checkpoint, f'{id_for_training_session}/siamese_network_epoch_{epoch+1}_batch_{i}.pth')
                scheduler.step()
            i += 1
        scheduler.step()
        epoch_loss = running_loss / len(train_loader)
        if rank == 0:
            log_output(f"Epoch [{epoch+1}/{num_epochs}], Training Loss: {epoch_loss:.4f}")

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict()
            }
            torch.save(checkpoint, f'{id_for_training_session}/siamese_network_epoch_{epoch+1}.pth')

            val_loss, val_accuracy = evaluate_single_image(model, val_loader, criterion, device, threshold=0.5, max_batches=100)
            log_output(f"Epoch [{epoch+1}/{num_epochs}], Validation Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.4f}")

    if rank == 0:
        test_loss, test_accuracy = evaluate_single_image(model, test_loader, criterion, device, threshold=0.5)
        log_output(f"Test Loss: {test_loss:.4f}, Accuracy: {test_accuracy:.4f}")
        torch.save(model.module.state_dict(), f'{id_for_training_session}/siamese_network.pth')
        log_output("Training completed and model saved.")

    dist.destroy_process_group()

def train_siamese_network(id_for_training_session, train_pairs, val_pairs, test_pairs, model_generator=DualSiameseNetwork50, num_epochs=10, batch_size=32, learning_rate=0.001, embedding_dim=128, margin=1.0, checkpoint_path=None, gpu_ids=None):

    if gpu_ids is None:
        gpu_ids = list(range(torch.cuda.device_count()))
    world_size = len(gpu_ids)
    log_output(f"World Size (Number of GPUs): {world_size}")
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(random.randint(12355, 12365))


    mp.spawn(train_worker,
             args=(gpu_ids, world_size, model_generator, id_for_training_session,
                   num_epochs, batch_size, learning_rate, embedding_dim, margin, train_pairs, val_pairs, test_pairs, checkpoint_path),
             nprocs=world_size,
             join=True)