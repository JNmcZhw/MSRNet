import os
import torch
from data import train_dataloader
from valid import _valid
import torch.nn.functional as F
import torch.nn as nn
from warmup_scheduler import GradualWarmupScheduler
from tqdm import tqdm


def _train(model, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = torch.nn.L1Loss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8)
    dataloader = train_dataloader(args.data_dir, args.batch_size, args.num_worker)
    max_iter = len(dataloader)
    warmup_epochs = 1
    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epoch - warmup_epochs,
                                                                  eta_min=1e-6)
    scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=warmup_epochs,
                                       after_scheduler=scheduler_cosine)

    epoch_start = 1
    if args.resume:
        state = torch.load(args.resume)
        epoch_start = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer'])
        model.load_state_dict(state['model'])
        print(f"Resuming from epoch {epoch_start}")

    best_psnr = -1

    for epoch_idx in range(epoch_start, args.num_epoch + 1):
        epoch_loss_content = 0
        epoch_loss_fft = 0
        model.train()

        loop = tqdm(enumerate(dataloader), total=max_iter, desc=f"Epoch [{epoch_idx}/{args.num_epoch}]")
        for iter_idx, batch_data in loop:
            input_img, label_img = batch_data
            input_img = input_img.to(device)
            label_img = label_img.to(device)

            optimizer.zero_grad()
            pred_img = model(input_img)

            # 多尺度 L1 Loss
            label_img2 = F.interpolate(label_img, scale_factor=0.5, mode='bilinear', align_corners=False)
            label_img4 = F.interpolate(label_img, scale_factor=0.25, mode='bilinear', align_corners=False)

            l1 = criterion(pred_img[0], label_img4)
            l2 = criterion(pred_img[1], label_img2)
            l3 = criterion(pred_img[2], label_img)

            loss_content = l1 + l2 + l3

            # 多尺度 FFT Loss
            def fft_stack(x):
                x_fft = torch.fft.fft2(x, dim=(-2, -1))
                return torch.stack((x_fft.real, x_fft.imag), -1)

            loss_fft = criterion(fft_stack(pred_img[0]), fft_stack(label_img4)) \
                       + criterion(fft_stack(pred_img[1]), fft_stack(label_img2)) \
                       + criterion(fft_stack(pred_img[2]), fft_stack(label_img))

            loss = loss_content + 0.1 * loss_fft
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01)
            optimizer.step()

            epoch_loss_content += loss_content.item()
            epoch_loss_fft += loss_fft.item()

            # 每个 iteration 更新 tqdm 描述
            loop.set_postfix({
                'Content Loss': f"{epoch_loss_content / (iter_idx + 1):.4f}",
                'FFT Loss': f"{epoch_loss_fft / (iter_idx + 1):.4f}"
            })

        # 学习率调度
        scheduler.step()

        # 验证 PSNR
        if epoch_idx % args.valid_freq == 0 or epoch_idx == args.num_epoch:
            val_psnr = _valid(model, args, epoch_idx)
            print(f"Epoch {epoch_idx}: Avg Content Loss={epoch_loss_content / max_iter:.4f}, "
                  f"Avg FFT Loss={epoch_loss_fft / max_iter:.4f}, PSNR={val_psnr:.2f} dB")
            if val_psnr >= best_psnr:
                best_psnr = val_psnr
                torch.save({'model': model.state_dict()}, os.path.join(args.model_save_dir, 'Best.pkl'))

        # 保存每轮模型
        if epoch_idx % args.save_freq == 0:
            save_path = os.path.join(args.model_save_dir, f'model_{epoch_idx}.pkl')
            torch.save({'model': model.state_dict()}, save_path)

    # 最终模型保存
    save_path = os.path.join(args.model_save_dir, 'Final.pkl')
    torch.save({'model': model.state_dict()}, save_path)
