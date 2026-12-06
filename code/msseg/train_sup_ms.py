import argparse
import logging
import os
import pprint

import torch
import numpy as np
from torch import nn
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from torch.optim import SGD
from torch.utils.data import DataLoader
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # added for this run: tensorboard not installed -> text log only
    class SummaryWriter:
        def __init__(self, *a, **k): pass
        def add_scalar(self, *a, **k): pass
import yaml

from dataset.semi import SemiDataset
from dataset.ms import MSSemiDataset
import random
import model.semseg.deeplabv3plus as dlv3
import torch.nn.functional as F
from model.semseg.deeplabv3plus import DeepLabV3Plus
from util.classes import CLASSES
from util.ohem import ProbOhemCrossEntropy2d
from util.utils import count_params, AverageMeter, intersectionAndUnion, init_log
from util.dist_helper import setup_distributed


parser = argparse.ArgumentParser(description='Supervised-only baseline (multi-sensor), from official UniMatch supervised.py')
parser.add_argument('--config', type=str, required=True)
parser.add_argument('--labeled-id-path', type=str, required=True)
parser.add_argument('--unlabeled-id-path', type=str, default=None)
parser.add_argument('--save-path', type=str, required=True)
parser.add_argument('--local_rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)
parser.add_argument('--val-list', type=str, default=None)
parser.add_argument('--test-list', type=str, default=None)


from supervised import evaluate  # the official evaluation, unchanged


def write_result(args, cfg, model, val_miou, val_iou, eval_mode, rank, logger, epoch):
    import json
    res = {'epoch': epoch, 'val_list': args.val_list, 'val_miou': float(val_miou),
           'val_iou': [float(x) for x in val_iou]}
    if args.test_list:
        testset = MSSemiDataset(cfg, 'val', id_path=args.test_list)
        sampler = torch.utils.data.distributed.DistributedSampler(testset)
        loader = DataLoader(testset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False, sampler=sampler)
        t_miou, t_iou = evaluate(model, loader, eval_mode, cfg)
        res.update(test_list=args.test_list, test_miou=float(t_miou), test_iou=[float(x) for x in t_iou])
        if rank == 0:
            for (cls_idx, iou) in enumerate(t_iou):
                logger.info('***** TEST ***** >>>> Class [{:} {:}] IoU: {:.2f}'.format(
                    cls_idx, CLASSES[cfg['dataset']][cls_idx], iou))
            logger.info('***** TEST FINAL (epoch %d) ***** >>>> MeanIoU: %.2f' % (epoch, t_miou))
    if rank == 0:
        json.dump(res, open(os.path.join(args.save_path, 'result.json'), 'w'), indent=1)


def main():
    args = parser.parse_args()

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)

    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    if rank == 0:
        all_args = {**cfg, **vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))
        
        writer = SummaryWriter(args.save_path)
        
        os.makedirs(args.save_path, exist_ok=True)

    cudnn.enabled = True
    cudnn.benchmark = True
    seed = int(cfg.get('seed', 0))
    random.seed(seed + rank); np.random.seed(seed + rank); torch.manual_seed(seed + rank)
    dlv3.AMP['on'] = bool(cfg.get('amp', False))
    if dlv3.AMP['on']:
        try:
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            with torch.autocast(dev, dtype=torch.bfloat16):
                F.conv2d(torch.randn(1, 8, 16, 16, device=dev), torch.randn(8, 8, 3, 3, device=dev),
                         padding=2, dilation=2).float().sum().item()
        except RuntimeError as e:
            dlv3.AMP['on'] = False
            print('bf16 autocast not supported here (%s): training in full precision' % str(e).split('\n')[0])

    model = DeepLabV3Plus(cfg)
    if rank == 0:
        logger.info('Total params: {:.1f}M\n'.format(count_params(model)))

    optimizer = SGD([{'params': model.backbone.parameters(), 'lr': cfg['lr']},
                     {'params': [param for name, param in model.named_parameters() if 'backbone' not in name],
                      'lr': cfg['lr'] * cfg['lr_multi']}], lr=cfg['lr'], momentum=0.9, weight_decay=1e-4)

    local_rank = int(os.environ["LOCAL_RANK"])
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda(local_rank)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False,
                                                      output_device=local_rank, find_unused_parameters=False)

    if cfg['criterion']['name'] == 'CELoss':
        criterion = nn.CrossEntropyLoss(**cfg['criterion']['kwargs']).cuda(local_rank)
    elif cfg['criterion']['name'] == 'OHEM':
        criterion = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).cuda(local_rank)
    else:
        raise NotImplementedError('%s criterion is not implemented' % cfg['criterion']['name'])

    # multi-sensor: the labelled list is repeated to the length of the unlabelled list (as the labelled loader of
    # the semi-supervised runs), so supervised-only training gets the same number of iterations
    nl = len([l for l in open(args.labeled_id_path).read().splitlines() if l.strip()])
    nu = len([l for l in open(args.unlabeled_id_path).read().splitlines() if l.strip()]) if args.unlabeled_id_path else 0
    trainset = MSSemiDataset(cfg, 'train_l', cfg['crop_size'], args.labeled_id_path, nsample=max(nl, nu))
    valset = MSSemiDataset(cfg, 'val', id_path=args.val_list)

    trainsampler = torch.utils.data.distributed.DistributedSampler(trainset)
    def seed_worker(worker_id):
        np.random.seed((torch.initial_seed() + worker_id) % 2 ** 32)

    trainloader = DataLoader(trainset, batch_size=cfg['batch_size'], pin_memory=True,
                             num_workers=int(cfg.get('num_workers', 1)), drop_last=True, sampler=trainsampler,
                             worker_init_fn=seed_worker)
    valsampler = torch.utils.data.distributed.DistributedSampler(valset)
    valloader = DataLoader(valset, batch_size=1, pin_memory=True, num_workers=1,
                           drop_last=False, sampler=valsampler)

    iters = 0
    total_iters = len(trainloader) * cfg['epochs']
    previous_best = 0.0
    epoch = -1

    if os.path.exists(os.path.join(args.save_path, 'latest.pth')):
        checkpoint = torch.load(os.path.join(args.save_path, 'latest.pth'), map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        epoch = checkpoint['epoch']
        previous_best = checkpoint['previous_best']
        
        if rank == 0:
            logger.info('************ Load from checkpoint at epoch %i\n' % epoch)
    
    for epoch in range(epoch + 1, cfg['epochs']):
        if rank == 0:
            logger.info('===========> Epoch: {:}, LR: {:.5f}, Previous best: {:.2f}'.format(
                epoch, optimizer.param_groups[0]['lr'], previous_best))

        model.train()
        total_loss = AverageMeter()

        trainsampler.set_epoch(epoch)

        for i, (img, mask) in enumerate(trainloader):

            img, mask = img.cuda(), mask.cuda()

            pred = model(img)

            loss = criterion(pred, mask)
            
            torch.distributed.barrier()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss.update(loss.item())

            iters = epoch * len(trainloader) + i
            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * cfg['lr_multi']

            if rank == 0:
                writer.add_scalar('train/loss_all', loss.item(), iters)
                writer.add_scalar('train/loss_x', loss.item(), iters)
            
            if (i % (max(2, len(trainloader) // 8)) == 0) and (rank == 0):
                logger.info('Iters: {:}, Total loss: {:.3f}'.format(i, total_loss.avg))

        last = epoch == cfg['epochs'] - 1
        if not last and (epoch + 1) % int(cfg.get('eval_every', 1)) != 0:
            if rank == 0:
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch,
                            'previous_best': previous_best}, os.path.join(args.save_path, 'latest.pth'))
            continue
        eval_mode = 'sliding_window' if cfg['dataset'] == 'cityscapes' else 'original'
        mIoU, iou_class = evaluate(model, valloader, eval_mode, cfg)

        if rank == 0:
            for (cls_idx, iou) in enumerate(iou_class):
                logger.info('***** Evaluation ***** >>>> Class [{:} {:}] '
                            'IoU: {:.2f}'.format(cls_idx, CLASSES[cfg['dataset']][cls_idx], iou))
            logger.info('***** Evaluation {} ***** >>>> MeanIoU: {:.2f}\n'.format(eval_mode, mIoU))
            
            writer.add_scalar('eval/mIoU', mIoU, epoch)
            for i, iou in enumerate(iou_class):
                writer.add_scalar('eval/%s_IoU' % (CLASSES[cfg['dataset']][i]), iou, epoch)

        if last:
            if rank == 0:
                logger.info('***** FINAL (epoch %d) ***** >>>> MeanIoU: %.2f' % (epoch, mIoU))
            write_result(args, cfg, model, mIoU, iou_class, eval_mode, rank, logger, epoch)
        is_best = mIoU > previous_best
        previous_best = max(mIoU, previous_best)
        if rank == 0:
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'previous_best': previous_best,
            }
            torch.save(checkpoint, os.path.join(args.save_path, 'latest.pth'))
            if is_best:
                torch.save(checkpoint, os.path.join(args.save_path, 'best.pth'))


if __name__ == '__main__':
    main()
