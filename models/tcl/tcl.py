import matplotlib.pyplot as plt
import torch
import argparse
import copy
import torch.nn.functional as F
import tqdm
import numpy as np
import torch.nn as nn
import torch.distributed as dist
import os.path as osp

from models.basic_template import TrainTask
from network import backbone_dict
from .tcl_wrapper import SimCLRWrapper
from utils.ops import convert_to_ddp, convert_to_cuda
from models import model_dict


@model_dict.register('tcl')
class TCL(TrainTask):

    def set_model(self):
        opt = self.opt
        encoder_type, dim_in = backbone_dict[opt.encoder_name]
        kwargs = {'encoder_type': encoder_type, 'in_dim': dim_in, 'fea_dim': opt.feat_dim, 'T': opt.temp,
                  'num_cluster': self.num_cluster, 'mixup_alpha': opt.mixup_alpha, 'num_samples': self.num_samples,
                  'scale1': opt.scale1, 'scale2': opt.scale2}
        if opt.arch == 'simclr':
            tcl = SimCLRWrapper(**kwargs)
        else:
            raise NotImplemented
        tcl.register_buffer('pseudo_labels', self.gt_labels.cpu())

        # [AML project] 3.3 negative-pair weighting
        self.neg_weighting = opt.method == 'weighted_negative'
        if self.neg_weighting:
            from .weighted_contrastive_loss import WeightedInstanceLoss
            tcl.neg_loss = WeightedInstanceLoss(opt.temp, opt.tau, opt.neg_r)
            # TRUE labels, used ONLY for the diagnostic precision/recall of down-weighted pairs
            clean = self.create_dataset(opt.data_folder, opt.dataset, train=True, transform=None,
                                        split_file=opt.split_file,
                                        split_part='train' if opt.split_file else None)[0].targets
            tcl.register_buffer('diag_clean_labels', torch.as_tensor(np.asarray(clean)).long(), persistent=False)
        self._neg_acc = {}

        if opt.syncbn:
            tcl = torch.nn.SyncBatchNorm.convert_sync_batchnorm(tcl)

        params = list(tcl.parameters())
        optimizer = torch.optim.SGD(params=params, lr=opt.learning_rate, momentum=opt.momentum,
                                    weight_decay=opt.weight_decay)
        tcl = convert_to_ddp(tcl)
        self.logger.modules = [tcl, optimizer]
        self.tcl = tcl
        self.optimizer = optimizer

        # [AML project] 3.1 temporal smoothing state
        self.temporal = None
        if opt.method == 'temporal':
            from .temporal_confidence import TemporalConfidenceSmoother
            self.temporal = TemporalConfidenceSmoother(self.num_samples, opt.beta).cuda()
            self.logger.append(self.temporal, name='temporal')

    @staticmethod
    def build_options():
        parser = argparse.ArgumentParser('Private arguments for training of different methods')

        parser.add_argument('--sep_gmm', action='store_true')

        parser.add_argument('--temp', type=float, help='temp for contrastive loss')
        parser.add_argument('--scale1', type=float)
        parser.add_argument('--scale2', type=float)

        parser.add_argument('--cls_loss_weight', type=float, default=1.0, help='cls_loss_weight')
        parser.add_argument('--align_loss_weight', type=float, default=1.0, help='align_loss_weight')
        parser.add_argument('--ent_loss_weight', type=float, default=1.0, help='ent_loss_weight')
        parser.add_argument('--ne_loss_weight', type=float, default=1.0, help='ne_loss_weight')
        parser.add_argument('--mixup_alpha', type=float, default=1.0, help='cls_loss_weight')

        parser.add_argument('--arch', type=str, default='simclr', help='simclr')

        # [AML project] method selector; defaults reproduce original TCL exactly
        parser.add_argument('--method', type=str, default='baseline',
                            choices=['baseline', 'temporal', 'dual_signal', 'dual_signal_v2', 'dual_signal_v3',
                                     'weighted_negative'])
        parser.add_argument('--beta', type=float, default=0.0, help='temporal smoothing factor (0 = baseline)')
        parser.add_argument('--tau', type=float, default=0.9, help='confidence threshold for negative weighting')
        parser.add_argument('--neg_r', type=float, default=1.0, help='negative-pair weight (1 = baseline)')
        parser.add_argument('--dual_disable', action='store_true',
                            help='3.2 switched off: method dual_signal but original detector output is used')
        parser.add_argument('--dual_variant', type=str, default=None,
                            choices=['rank_avg', 'diag_gmm', 'agree', 'warm_init'],
                            help='3.2 v2 (method dual_signal_v2): how the two signals are combined')
        parser.add_argument('--dual_v3_variant', type=str, default=None, choices=['agree', 'gmm2d'],
                            help='3.2 v3 (method dual_signal_v3): signal 1 + AUM, agreement rule or 2-D GMM')
        parser.add_argument('--aum_log', action='store_true',
                            help='diagnostic: log per-image margin / AUM (Pleiss et al. 2020); no effect on training')
        parser.add_argument('--deterministic', action='store_true',
                            help='bit-reproducible GPU algorithms (equivalence checks only; slower)')
        parser.add_argument('--debug_trace', action='store_true',
                            help='write full-precision losses and w_i per refresh (equivalence checks only)')

        return parser

    def train(self, inputs, indices, n_iter):
        opt = self.opt

        is_warmup = not (self.cur_epoch >= opt.warmup_epochs)
        self.tcl.module.warmup = is_warmup

        images, _ = inputs
        self.tcl.train()

        im_w, im_q, im_k = images

        # compute loss
        contrastive_loss, cls_loss1, cls_loss2, ent_loss, ne_loss, align_loss = self.tcl(im_w, im_q, im_k, indices)

        # SGD
        self.optimizer.zero_grad()
        loss = contrastive_loss + \
               opt.cls_loss_weight * (cls_loss1 + cls_loss2) + \
               opt.ent_loss_weight * ent_loss + \
               opt.ne_loss_weight * ne_loss + \
               opt.align_loss_weight * align_loss
        loss.backward()
        self.optimizer.step()
        self.logger.msg([contrastive_loss, cls_loss1, cls_loss2, ent_loss, ne_loss, align_loss], n_iter)
        if self.neg_weighting and not is_warmup:
            for k, v in self.tcl.module.neg_loss.last_stats.items():
                tot, cnt = self._neg_acc.get(k, (0.0, 0))
                self._neg_acc[k] = (tot + v, cnt + 1)
        if opt.debug_trace:
            from utils.ops import is_root_worker
            if is_root_worker():
                vals = [contrastive_loss, cls_loss1, cls_loss2, ent_loss, ne_loss, align_loss, loss]
                with open(osp.join(self.run_dir, 'loss_trace.txt'), 'a') as f:
                    f.write(f'{n_iter} ' + ' '.join(repr(float(v)) for v in vals) + '\n')

    def extract_features(self, model, loader):
        opt = self.opt
        features = torch.zeros(len(loader.dataset), opt.feat_dim).cuda()
        all_labels = torch.zeros(len(loader.dataset)).cuda()
        cluster_labels = torch.zeros(len(loader.dataset), self.num_cluster).cuda()

        model.eval()
        encoder = model.module.encoder_q
        classifier = model.module.classifier_q
        projector = model.module.projector_q

        local_features = []
        local_labels = []
        local_cluster_labels = []
        want_logits = getattr(self, '_want_logits', False)   # [AML project] AUM logging only
        local_logits = []
        for inputs in tqdm.tqdm(loader, disable=not self.verbose):
            images, labels = convert_to_cuda(inputs)
            local_labels.append(labels)
            x = encoder(images)
            logits = classifier(x)
            if want_logits:
                local_logits.append(logits.detach())
            local_cluster_labels.append(F.softmax(logits, dim=1))
            local_features.append(F.normalize(projector(x), dim=1))
        local_features = torch.cat(local_features, dim=0)
        local_labels = torch.cat(local_labels, dim=0)
        local_cluster_labels = torch.cat(local_cluster_labels, dim=0)

        indices = torch.Tensor(list(iter(loader.sampler))).long().cuda()

        features.index_add_(0, indices, local_features)
        all_labels.index_add_(0, indices, local_labels.float())
        cluster_labels.index_add_(0, indices, local_cluster_labels.float())
        if want_logits:
            all_logits = torch.zeros(len(loader.dataset), self.num_cluster).cuda()
            all_logits.index_add_(0, indices, torch.cat(local_logits, dim=0).float())
            self._last_logits = all_logits

        if dist.is_initialized():
            dist.all_reduce(features, op=dist.ReduceOp.SUM)
            dist.all_reduce(all_labels, op=dist.ReduceOp.SUM)
            dist.all_reduce(cluster_labels, op=dist.ReduceOp.SUM)

            mask = torch.norm(features, dim=1) > 1.5
            all_labels[mask] = all_labels[mask] / dist.get_world_size()
            cluster_labels[mask] = cluster_labels[mask] / dist.get_world_size()
            if want_logits:   # [AML project] same reduction as cluster_labels (padded duplicates averaged)
                dist.all_reduce(self._last_logits, op=dist.ReduceOp.SUM)
                self._last_logits[mask] = self._last_logits[mask] / dist.get_world_size()
            features = F.normalize(features, dim=1)
        labels = all_labels.long()
        return features, cluster_labels, labels

    def hist(self, assignments, is_clean, labels, n_iter, sample_type='context_assignments_hist'):
        fig, ax = plt.subplots()
        ax.hist(assignments[is_clean, labels[is_clean]].cpu().numpy(), label='clean', bins=100, alpha=0.5)
        ax.hist(assignments[~is_clean, labels[~is_clean]].cpu().numpy(), label='noisy', bins=100, alpha=0.5)
        ax.legend()
        import io
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf)
        buf.seek(0)
        img = Image.open(buf)
        self.logger.save_image(img, n_iter, sample_type=sample_type)
        plt.close()

    @torch.no_grad()
    def psedo_labeling(self, n_iter):
        opt = self.opt
        assert not opt.whole_dataset

        self.logger.msg_str('Generating the psedo-labels')

        labels = self.gt_labels
        confidence, context_assignments, features, cluster_labels, = self.correct_labels(self.tcl, labels)
        confidence = self.postprocess_confidence(confidence)
        self.tcl.module.confidences.copy_(confidence.float())
        if opt.debug_trace:
            from utils.ops import is_root_worker
            if is_root_worker():
                import os
                os.makedirs(osp.join(self.run_dir, 'w_trace'), exist_ok=True)
                np.save(osp.join(self.run_dir, 'w_trace', f'w_after_epoch{getattr(self, "epochs_done", 0):03d}.npy'),
                        self.tcl.module.confidences.cpu().numpy())

        self.evaluate(self.tcl, features, confidence, cluster_labels, labels, context_assignments, n_iter)

    def evaluate(self, model, features, confidence, cluster_labels, labels, context_assignments, n_iter):
        """[AML project] per-epoch evaluation on the NOISY validation split only.
        Clean labels are used for diagnostics (AUROC, train acc) only, never for selection.
        The test set is evaluated once, in on_train_end(), from best.pth."""
        opt = self.opt
        clean_labels = torch.Tensor(
            self.create_dataset(opt.data_folder, opt.dataset, train=True, transform=None,
                                split_file=opt.split_file, split_part='train' if opt.split_file else None
                                )[0].targets).cuda().long()

        is_clean = clean_labels.cpu().numpy() == labels.cpu().numpy()
        self.hist(context_assignments, is_clean, labels, n_iter)
        train_acc = (torch.argmax(cluster_labels, dim=1) == clean_labels).float().mean()

        estimated_noise_ratio = (confidence > 0.5).float().mean().item()
        if opt.scale1 is None:
            self.tcl.module.scale1 = estimated_noise_ratio
        if opt.scale2 is None:
            self.tcl.module.scale2 = estimated_noise_ratio

        noise_accuracy = ((confidence > 0.5) == (clean_labels == labels)).float().mean()
        from sklearn.metrics import roc_auc_score
        context_noise_auc = roc_auc_score(is_clean, confidence.cpu().numpy())

        row = {'epoch': getattr(self, 'epochs_done', 0), 'n_iter': n_iter,
               'estimated_clean_ratio': estimated_noise_ratio, 'noise_accuracy': noise_accuracy.item(),
               'auroc': float(context_noise_auc), 'train_acc_clean': train_acc.item(),
               'mean_w': confidence.mean().item()}

        if self.val_loader is not None:
            from utils.knn_monitor import knn_predict
            val_features, val_cluster_labels, val_labels = self.extract_features(model, self.val_loader)
            val_acc = (torch.argmax(val_cluster_labels, dim=1) == val_labels).float().mean().item()
            val_knn = knn_predict(val_features, features, labels, classes=self.num_cluster,
                                  knn_k=200, knn_t=0.1)[:, 0]
            val_knn_acc = (val_knn == val_labels).float().mean().item()
            row.update(val_acc_noisy=val_acc, val_knn_acc_noisy=val_knn_acc)
            self.logger.msg([estimated_noise_ratio, noise_accuracy, context_noise_auc, train_acc,
                             val_acc, val_knn_acc], n_iter)
            self.maybe_save_best(val_acc)
        else:
            self.logger.msg([estimated_noise_ratio, noise_accuracy, context_noise_auc, train_acc], n_iter)

        if getattr(self, 'epoch_times', None):
            row['epoch_time_s'] = self.epoch_times[-1]
        row['peak_mem_gb'] = torch.cuda.max_memory_allocated() / 1024 ** 3
        row.update(self.extra_epoch_stats(is_clean, confidence))
        self.append_history(row)

    def extra_epoch_stats(self, is_clean, confidence):
        """[AML project] hook: each modification can add its own diagnostics to history.jsonl."""
        stats = {}
        if getattr(self, 'neg_weighting', False):
            # epoch means over training iterations (empty during warm-up)
            stats['neg_active'] = int(bool(self._neg_acc))
            for k, (tot, cnt) in self._neg_acc.items():
                stats[k] = tot / cnt
            self._neg_acc = {}
        if getattr(self, '_dual', None) is not None:
            from sklearn.metrics import roc_auc_score
            d = self._dual
            stats.update(d['stats'])
            stats['auroc_1d'] = float(roc_auc_score(is_clean, d['w1d']))   # auroc (logged) uses 2-D w_i
            stats['auroc_s2_only'] = float(roc_auc_score(is_clean, 1.0 - d['s2']))
            epoch = getattr(self, 'epochs_done', 0)
            if epoch % 10 == 0 or epoch == self.opt.epochs or epoch == self.opt.warmup_epochs:
                from utils.ops import is_root_worker
                if is_root_worker():
                    import os
                    sd = osp.join(self.run_dir, 'dual_snapshots')
                    os.makedirs(sd, exist_ok=True)
                    np.savez_compressed(osp.join(sd, f'epoch{epoch:03d}.npz'), s1=d['s1'], s2=d['s2'],
                                        w1d=d['w1d'], w2d=d['w2d'], is_clean=is_clean,
                                        labels=self.gt_labels.cpu().numpy())
        if getattr(self, '_aum', None) is not None:
            from sklearn.metrics import roc_auc_score
            from scipy.stats import spearmanr
            a = self._aum
            neg_aum = -a['aum']
            stats['aum_count'] = a['aum_count']
            stats['aum_auroc'] = float(roc_auc_score(is_clean, a['aum']))          # high AUM = clean
            stats['margin_auroc'] = float(roc_auc_score(is_clean, a['margin']))
            stats['aum_corr_s1'] = float(np.corrcoef(neg_aum, a['s1'])[0, 1])
            stats['aum_corr_s2'] = float(np.corrcoef(neg_aum, a['s2'])[0, 1])
            stats['aum_spearman_s1'] = float(spearmanr(neg_aum, a['s1'])[0])
            stats['aum_spearman_s2'] = float(spearmanr(neg_aum, a['s2'])[0])
            stats['s1_auroc'] = float(roc_auc_score(is_clean, -a['s1']))
            stats['s2_auroc'] = float(roc_auc_score(is_clean, -a['s2']))
            stats['corr_s1_s2'] = float(np.corrcoef(a['s1'], a['s2'])[0, 1])
            epoch = getattr(self, 'epochs_done', 0)
            if epoch in (20, 50, 100) or epoch == self.opt.epochs or epoch % 10 == 0:
                from utils.ops import is_root_worker
                if is_root_worker():
                    import os
                    sd = osp.join(self.run_dir, 'aum_snapshots')
                    os.makedirs(sd, exist_ok=True)
                    np.savez_compressed(osp.join(sd, f'epoch{epoch:03d}.npz'), is_clean=is_clean,
                                        labels=self.gt_labels.cpu().numpy(), **a)
        if self.temporal is not None:
            from sklearn.metrics import roc_auc_score
            stats.update(self.temporal.last_stats)
            raw = self._raw_confidence.cpu().numpy()
            stats['auroc_raw'] = float(roc_auc_score(is_clean, raw))   # auroc (logged) uses smoothed w_i
            epoch = getattr(self, 'epochs_done', 0)
            if stats.get('temporal_active') and (epoch % 10 == 0 or epoch == self.opt.epochs or
                                                 stats.get('temporal_num_updates') == 1):
                from utils.ops import is_root_worker
                if is_root_worker():
                    import os
                    d = osp.join(self.run_dir, 'temporal_snapshots')
                    os.makedirs(d, exist_ok=True)
                    np.savez_compressed(osp.join(d, f'epoch{epoch:03d}.npz'), raw=raw,
                                        smoothed=confidence.cpu().numpy(), is_clean=is_clean)
        return stats

    # ---------------- [AML project] bookkeeping ----------------
    @property
    def run_dir(self):
        return self.logger.save_root if hasattr(self.logger, 'save_root') else \
            osp.dirname(self.logger.models_save_dir)

    def append_history(self, row):
        from utils.ops import is_root_worker
        if not is_root_worker():
            return
        import json
        with open(osp.join(self.run_dir, 'history.jsonl'), 'a') as f:
            f.write(json.dumps(row) + '\n')

    def maybe_save_best(self, val_acc):
        """Keep the epoch with best noisy-validation accuracy; ties keep the earlier epoch."""
        epoch = getattr(self, 'epochs_done', 0)
        if epoch == 0:  # evaluation before any training step
            return
        if val_acc > getattr(self, 'best_val_acc', -1.0):
            self.best_val_acc = val_acc
            self.best_epoch = epoch
            from utils.ops import is_root_worker
            if is_root_worker():
                torch.save({'model': self.tcl.module.state_dict(), 'epoch': epoch, 'val_acc': val_acc},
                           osp.join(self.run_dir, 'best.pth'))
            if dist.is_initialized():
                dist.barrier()

    @torch.no_grad()
    def on_train_end(self, n_iter):
        """Evaluate the test set ONCE, from best.pth, and write results.json."""
        import json
        from utils.ops import is_root_worker
        opt = self.opt
        if dist.is_initialized():
            dist.barrier()
        best_path = osp.join(self.run_dir, 'best.pth')
        if osp.exists(best_path):
            ckpt = torch.load(best_path, map_location='cuda')
            self.tcl.module.load_state_dict(ckpt['model'])
        test_features, test_cluster_labels, test_labels = self.extract_features(self.tcl, self.test_loader)
        test_acc = (torch.argmax(test_cluster_labels, dim=1) == test_labels).float().mean().item()
        # feature k-NN diagnostic (clean train labels, diagnostic only, as in original TCL)
        from utils.knn_monitor import knn_predict
        train_features, _, _ = self.extract_features(self.tcl, self.memory_loader)
        clean_train = torch.Tensor(
            self.create_dataset(opt.data_folder, opt.dataset, train=True, transform=None,
                                split_file=opt.split_file, split_part='train' if opt.split_file else None
                                )[0].targets).cuda().long()
        knn = knn_predict(test_features, train_features, clean_train, classes=self.num_cluster,
                          knn_k=200, knn_t=0.1)[:, 0]
        test_knn_acc = (knn == test_labels).float().mean().item()
        noisy = self.gt_labels.cpu().numpy()
        results = {
            'run_name': opt.run_name, 'method': opt.method, 'dataset': opt.dataset,
            'label_file': opt.label_file, 'split_file': opt.split_file, 'seed': opt.seed,
            'beta': opt.beta, 'tau': opt.tau, 'neg_r': opt.neg_r, 'dual_variant': getattr(opt, 'dual_variant', None),
            'dual_v3_variant': getattr(opt, 'dual_v3_variant', None),
            'epochs': opt.epochs, 'warmup_epochs': opt.warmup_epochs,
            'batch_size_per_gpu': opt.batch_size,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,
            'lr_effective': opt.learning_rate,
            'actual_noise_rate_train': float((noisy != clean_train.cpu().numpy()).mean()),
            'best_epoch': getattr(self, 'best_epoch', None),
            'best_val_acc_noisy': getattr(self, 'best_val_acc', None),
            'test_acc': test_acc, 'test_knn_acc': test_knn_acc,
            'mean_epoch_time_s': float(np.mean(self.epoch_times)) if self.epoch_times else None,
            'gpu_hours': float(np.sum(self.epoch_times)) / 3600 *
                         (dist.get_world_size() if dist.is_initialized() else 1),
            'peak_mem_gb': torch.cuda.max_memory_allocated() / 1024 ** 3,
        }
        self.logger.msg_str(f'FINAL (best epoch {results["best_epoch"]}): test_acc={test_acc:.4f}')
        if is_root_worker():
            with open(osp.join(self.run_dir, 'results.json'), 'w') as f:
                json.dump(results, f, indent=2)

    def correct_labels(self, model, labels):
        opt = self.opt

        self._want_logits = self.aum_enabled()
        features, cluster_labels, _ = self.extract_features(model, self.memory_loader)
        self._want_logits = False
        confidence, context_assignments, centers = self.noise_detect(cluster_labels, labels, features)

        model.module.prototypes.copy_(centers)
        model.module.context_assignments.copy_(context_assignments.float())

        return confidence, context_assignments, features, cluster_labels

    def postprocess_confidence(self, confidence):
        """[AML project] hook for 3.1 temporal smoothing. Baseline: identity."""
        if self.temporal is None:
            return confidence
        from .temporal_confidence import smoothing_active
        self._raw_confidence = confidence.detach().clone()
        active = smoothing_active(getattr(self, 'epochs_done', 0), self.opt.warmup_epochs)
        return self.temporal(confidence, active)

    def noise_detect(self, cluster_labels, labels, features):
        """[AML project] hook for 3.2 two-signal detector. Baseline: original TCL detector.
        The original 1-D detector always runs; its output is the fallback for 3.2."""
        confidence, context_assignments, centers = self.noise_detect_original(cluster_labels, labels, features)
        if self.aum_enabled():
            self.update_aum(labels, cluster_labels, context_assignments, confidence)
        if self.opt.method not in ('dual_signal', 'dual_signal_v2', 'dual_signal_v3') or self.opt.dual_disable:
            return confidence, context_assignments, centers
        if self.opt.method == 'dual_signal_v3':
            from .dual_signal_v3 import v3_active
            if not v3_active(getattr(self, 'epochs_done', 0), self.opt.warmup_epochs):
                return confidence, context_assignments, centers   # AUM needs history: original detector
        # signal (a): exactly the score the original detector uses
        s1 = - context_assignments[torch.arange(labels.size(0)), labels]
        s1 = s1.cpu().numpy()
        s1 = (s1 - s1.min()) / (s1.max() - s1.min())
        w1d = confidence.cpu().numpy()
        if self.opt.method == 'dual_signal':
            from .dual_signal_noise_detector import dual_signal_detect
            w, stats, s2 = dual_signal_detect(s1, cluster_labels.detach().cpu().numpy(), labels.cpu().numpy(),
                                              self.num_cluster, bool(self.opt.sep_gmm), w1d)
        elif self.opt.method == 'dual_signal_v3':   # signal 2 = AUM (history-based)
            from .dual_signal_v3 import dual_signal_v3_detect
            if not self.opt.dual_v3_variant:
                raise ValueError('method dual_signal_v3 needs dual_v3_variant in the config')
            w, stats, s2 = dual_signal_v3_detect(self.opt.dual_v3_variant, s1, self._aum['aum'],
                                                 labels.cpu().numpy(), self.num_cluster,
                                                 bool(self.opt.sep_gmm), w1d)
        else:   # 3.2 v2: alternative ways to combine the same two signals
            from .dual_signal_v2 import dual_signal_v2_detect
            if not self.opt.dual_variant:
                raise ValueError('method dual_signal_v2 needs dual_variant in the config')
            w, stats, s2 = dual_signal_v2_detect(self.opt.dual_variant, s1, cluster_labels.detach().cpu().numpy(),
                                                 labels.cpu().numpy(), self.num_cluster,
                                                 bool(self.opt.sep_gmm), w1d)
        self.dual_total_fallbacks = getattr(self, 'dual_total_fallbacks', 0) + stats['dual_num_fallbacks']
        stats['dual_total_fallbacks'] = self.dual_total_fallbacks
        self._dual = {'stats': stats, 's1': s1, 's2': s2, 'w1d': w1d, 'w2d': w}
        return torch.from_numpy(w).float().cuda(), context_assignments, centers

    # ---------------- [AML project] AUM (area under the margin) tracking ----------------
    def aum_enabled(self):
        return bool(getattr(self.opt, 'aum_log', False)) or self.opt.method == 'dual_signal_v3'

    def update_aum(self, labels, cluster_labels, context_assignments, confidence):
        """margin_i = logit(given label) - max logit(other classes), from the per-epoch pass over all
        training images (memory_loader, test transform, eval mode, no gradient). AUM_i = running mean of
        margin_i over the refreshes after epochs 1, 2, ... (the refresh before any training is skipped).
        Diagnostic unless method == dual_signal_v3. Not checkpointed (a resumed run restarts the mean)."""
        logits = self._last_logits
        n = labels.size(0)
        ar = torch.arange(n, device=logits.device)
        given = logits[ar, labels]
        other = logits.clone()
        other[ar, labels] = -float('inf')
        margin = (given - other.max(dim=1).values).double()
        st = getattr(self, 'aum_state', None)
        if st is None:
            st = self.aum_state = {'sum': torch.zeros(n, dtype=torch.float64, device=logits.device), 'count': 0}
        epoch = getattr(self, 'epochs_done', 0)
        if epoch >= 1:
            st['sum'] += margin
            st['count'] += 1
        aum = (st['sum'] / st['count']) if st['count'] > 0 else margin
        s1 = - context_assignments[torch.arange(n), labels]
        s1 = s1.cpu().numpy()
        s1 = (s1 - s1.min()) / (s1.max() - s1.min())
        p = cluster_labels[torch.arange(n), labels].double().cpu().numpy()
        s2 = 1.0 - p
        s2 = (s2 - s2.min()) / (s2.max() - s2.min() + 1e-8)
        self._aum = {'margin': margin.cpu().numpy(), 'aum': aum.cpu().numpy(), 'aum_count': st['count'],
                     's1': s1, 's2': s2, 'w1d': confidence.cpu().numpy()}

    def noise_detect_original(self, cluster_labels, labels, features):
        opt = self.opt

        centers = F.normalize(cluster_labels.T.mm(features), dim=1)
        context_assignments_logits = features.mm(centers.T) / opt.temp
        context_assignments = F.softmax(context_assignments_logits, dim=1)
        losses = - context_assignments[torch.arange(labels.size(0)), labels]
        losses = losses.cpu().numpy()[:, np.newaxis]
        losses = (losses - losses.min()) / (losses.max() - losses.min())
        labels = labels.cpu().numpy()

        from sklearn.mixture import GaussianMixture
        confidence = np.zeros((losses.shape[0],))
        if opt.sep_gmm:
            for i in range(self.num_cluster):
                mask = labels == i
                c = losses[mask, :]
                gm = GaussianMixture(n_components=2, random_state=0).fit(c)
                pdf = gm.predict_proba(c)
                confidence[mask] = (pdf / pdf.sum(1)[:, np.newaxis])[:, np.argmin(gm.means_)]
        else:
            gm = GaussianMixture(n_components=2, random_state=0).fit(losses)
            pdf = gm.predict_proba(losses)
            confidence = (pdf / pdf.sum(1)[:, np.newaxis])[:, np.argmin(gm.means_)]
        confidence = torch.from_numpy(confidence).float().cuda()
        return confidence, context_assignments, centers

    def test(self, n_iter):
        pass

    def train_transform(self, normalize):
        '''
        simclr transform
        :param normalize:
        :return:
        '''
        import torchvision.transforms as transforms
        from utils import TwoCropTransform

        opt = self.opt
        train_transform = [
            transforms.RandomResizedCrop(size=opt.img_size, scale=(opt.resized_crop_scale, 1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomSolarize(threshold=128, p=0.5),
            transforms.ToTensor(),
            normalize
        ]

        weak_transform = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(opt.img_size,
                                  padding=int(opt.img_size * 0.125)),
            transforms.ToTensor(),
            normalize
        ]

        train_transform = transforms.Compose(train_transform)
        weak_transform = transforms.Compose(weak_transform)

        def ThreeCropTransform(img):
            return [weak_transform(img), ] + TwoCropTransform(train_transform)(img)

        return ThreeCropTransform
