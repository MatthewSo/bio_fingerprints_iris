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
from architectures.resnet_siamese_network import SiameseNetwork
from evaluation.evaluate import evaluate
from loading.datasets import LazyFingerprintIrisDataset
from log.log_output import log_output
from torch.utils.tensorboard import SummaryWriter

def train_worker(rank, world_size, num_epochs, batch_size, learning_rate, embedding_dim, margin, train_pairs, val_pairs, test_pairs, checkpoint_name="image_model", checkpoint_path=None):
    rank = rank
    dist.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)

    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    if rank == 0:
        writer = SummaryWriter()

    log_output(f"Process rank {rank}/{world_size}, using device: {device}")

    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)
    random.seed(42 + rank)

    transform_common = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset = LazyFingerprintIrisDataset(train_pairs, transform_iris=transform_common, transform_fingerprint=transform_common)
    val_dataset = LazyFingerprintIrisDataset(val_pairs, transform_iris=test_transform, transform_fingerprint=test_transform)
    test_dataset = LazyFingerprintIrisDataset(test_pairs, transform_iris=test_transform, transform_fingerprint=test_transform)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, num_workers=3, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, sampler=val_sampler, num_workers=1, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, sampler=test_sampler, num_workers=4, pin_memory=True)

    model = SiameseNetwork(embedding_dim=embedding_dim).to(device)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank], output_device=rank)

    criterion = ContrastiveLoss(margin=margin).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    start_epoch = 0

    if checkpoint_path is not None:
        if rank == 0:
            log_output(f"Loading checkpoint from {checkpoint_path}")
        map_location = {'cuda:%d' % 0: 'cuda:%d' % rank}
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1  # Start from the next epoch

    # Training loop starting from start_epoch
    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0

        train_sampler.set_epoch(epoch)

        if rank == 0:
            log_output(f"Starting Epoch [{epoch+1}/{num_epochs}]")

        i = 0
        for iris_img, fingerprint_img, label, _, _ in train_loader:
            model.train()
            iris_img, fingerprint_img, label = iris_img.to(device), fingerprint_img.to(device), label.to(device)

            optimizer.zero_grad()
            output1, output2 = model(iris_img, fingerprint_img)
            loss = criterion(output1, output2, label)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)  # Gradient clipping
            optimizer.step()

            running_loss += loss.item()

            if i % 100 == 0 and rank == 0:
                val_loss, val_accuracy = evaluate(model, val_loader, criterion, device, threshold=0.5, max_batches=10)
                log_output(f"Rank {rank} - Epoch [{epoch+1}/{num_epochs}], Batch [{i}/{len(train_loader)}], Validation Loss: {val_loss}, Accuracy: {val_accuracy:.4f}")
                train_loss, train_accuracy = evaluate(model, train_loader, criterion, device, threshold=0.5, max_batches=10)
                log_output(f"Rank {rank} - Epoch [{epoch+1}/{num_epochs}], Batch [{i}/{len(train_loader)}], Training Loss: {train_loss}, Accuracy: {train_accuracy:.4f}")

                # Log to TensorBoard
                global_step = epoch * len(train_loader) + i
                writer.add_scalar('Loss/train', train_loss, global_step)
                writer.add_scalar('Accuracy/train', train_accuracy, global_step)
                writer.add_scalar('Loss/val', val_loss, global_step)
                writer.add_scalar('Accuracy/val', val_accuracy, global_step)

            if i % 10000 == 0:
                val_loss, val_accuracy = evaluate(model, val_loader, criterion, device, threshold=0.5, max_batches=10)
                log_output(f"Rank {rank} - Epoch [{epoch+1}/{num_epochs}], Batch [{i}/{len(train_loader)}], Validation Loss: {val_loss}, Accuracy: {val_accuracy:.4f}")

                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict()
                }
                torch.save(checkpoint, f'{checkpoint_name}_{epoch+1}_batch_{i}.pth')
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
            torch.save(checkpoint, f'{checkpoint_name}_epoch_{epoch+1}.pth')

            val_loss, val_accuracy = evaluate(model, val_loader, criterion, device, threshold=0.5, max_batches=100)
            log_output(f"Epoch [{epoch+1}/{num_epochs}], Validation Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.4f}")

            writer.add_scalar('Loss/train_epoch', epoch_loss, epoch)
            writer.add_scalar('Loss/val_epoch', val_loss, epoch)
            writer.add_scalar('Accuracy/val_epoch', val_accuracy, epoch)

    if rank == 0:
        test_loss, test_accuracy = evaluate(model, test_loader, criterion, device, threshold=0.5)
        log_output(f"Test Loss: {test_loss:.4f}, Accuracy: {test_accuracy:.4f}")
        torch.save(model.module.state_dict(), f'{checkpoint_name}.pth')
        log_output("Training completed and model saved.")
        writer.close()

    dist.destroy_process_group()

def train_image_siamese_network(train_pairs, val_pairs, test_pairs,num_epochs=10, batch_size=32, learning_rate=0.001, embedding_dim=128, margin=1.0, checkpoint_name="siamese_model", checkpoint_path=None):
    world_size = torch.cuda.device_count() - 1
    log_output(f"World Size (Number of GPUs): {world_size}")
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(random.randint(12355, 12365))

    mp.spawn(train_worker,
             args=(world_size,
                   num_epochs, batch_size, learning_rate, embedding_dim, margin, train_pairs, val_pairs, test_pairs, checkpoint_name, checkpoint_path),
             nprocs=world_size,
             join=True)