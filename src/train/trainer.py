from __future__ import annotations

import csv
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.collate import sequence_collate_fn
from src.data.dataset import SequenceDataset
from src.data.feature_store import FeatureStore
from src.eval.evaluate_ranking import evaluate_model
from src.models.losses import graph_smoothness_loss, sampled_softmax_loss
from src.models.seqrec import SequentialRecommender
from src.utils.config import dump_yaml, resolve_experiment_config
from src.utils.io import ensure_dir, load_pickle, save_json
from src.utils.logger import get_logger
from src.utils.seed import seed_everything


@dataclass
class RunPaths:
    run_name: str
    log_file: Path
    config_snapshot: Path
    history_csv: Path
    valid_json: Path
    test_json: Path
    checkpoint: Path
    manifest_csv: Path


def infer_model_defaults(cfg: dict[str, Any]) -> dict[str, Any]:
    model_cfg = cfg.setdefault('model', {})
    train_cfg = cfg.setdefault('train', {})
    eval_cfg = cfg.setdefault('eval', {})
    exp_cfg = cfg.setdefault('experiment', {})
    model_name = str(exp_cfg.get('model_name') or model_cfg.get('model_name') or 'unknown')
    model_cfg.setdefault('model_name', model_name)

    if 'backbone' not in model_cfg:
        model_cfg['backbone'] = 'gru4rec' if model_name == 'gru4rec' else 'sasrec'
    if 'use_text' not in model_cfg:
        model_cfg['use_text'] = model_name not in {'gru4rec', 'sasrec_id'}
    if 'use_image' not in model_cfg:
        model_cfg['use_image'] = model_name in {'sasrec_text_image', 'pamsrec_base', 'pamsrec_full'}
    if 'use_gate' not in model_cfg:
        model_cfg['use_gate'] = model_name.startswith('pamsrec')
    if 'use_graph' not in model_cfg:
        model_cfg['use_graph'] = model_name == 'pamsrec_full'
    if 'use_rating' not in model_cfg:
        model_cfg['use_rating'] = model_name.startswith('pamsrec')
    if 'use_time' not in model_cfg:
        model_cfg['use_time'] = model_name.startswith('pamsrec')

    train_cfg.setdefault('batch_size', 128)
    train_cfg.setdefault('epochs', 20)
    train_cfg.setdefault('lr', 1e-3)
    train_cfg.setdefault('weight_decay', 1e-5)
    train_cfg.setdefault('num_negatives', 50)
    train_cfg.setdefault('patience', 3)
    train_cfg.setdefault('seed', 42)
    train_cfg.setdefault('num_workers', 0)
    train_cfg.setdefault('mixed_precision', True)
    train_cfg.setdefault('gradient_clip_norm', 1.0)
    train_cfg.setdefault('cpu_num_threads', 1)
    train_cfg.setdefault('early_stop_metric', f"ndcg@{eval_cfg.get('topk', 10)}")
    train_cfg.setdefault('lambda_graph', 1e-3 if model_cfg.get('use_graph') else 0.0)

    eval_cfg.setdefault('topk', 10)
    eval_cfg.setdefault('batch_size', train_cfg['batch_size'])
    eval_cfg.setdefault('candidate_chunk_size', 4096)
    return cfg


def _resolve_path(project_root: Path, path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return project_root / path


def build_run_paths(cfg: dict[str, Any], project_root: Path) -> RunPaths:
    output_cfg = cfg.get('output', {})
    exp_cfg = cfg['experiment']
    data_cfg = cfg['data']

    run_prefix = str(output_cfg.get('run_prefix', 'run'))
    model_name = str(exp_cfg['model_name'])
    dataset_name = str(data_cfg.get('dataset_name', 'dataset'))
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    run_name = f'{run_prefix}_{dataset_name}_{model_name}_{timestamp}'

    outputs_root = _resolve_path(project_root, data_cfg.get('outputs_dir', 'outputs'))
    logs_dir = ensure_dir(outputs_root / 'logs')
    metrics_dir = ensure_dir(outputs_root / 'metrics')
    checkpoints_dir = ensure_dir(outputs_root / 'checkpoints')

    return RunPaths(
        run_name=run_name,
        log_file=logs_dir / f'{run_name}.log',
        config_snapshot=logs_dir / f'{run_name}.resolved.yaml',
        history_csv=metrics_dir / f'{run_name}_history.csv',
        valid_json=metrics_dir / f'{run_name}_valid_best.json',
        test_json=metrics_dir / f'{run_name}_test.json',
        checkpoint=checkpoints_dir / f'{run_name}.pt',
        manifest_csv=project_root / 'run_manifest.csv',
    )


def append_manifest(paths: RunPaths, cfg: dict[str, Any], best_epoch: int, test_metrics: dict[str, Any]) -> None:
    fieldnames = ['run_id', 'stage', 'dataset', 'model', 'seed', 'config_path', 'best_epoch', 'recall@10', 'ndcg@10', 'note']
    manifest_exists = paths.manifest_csv.exists()
    row = {
        'run_id': paths.run_name,
        'stage': 'train_eval',
        'dataset': cfg['data'].get('dataset_name', 'dataset'),
        'model': cfg['experiment'].get('model_name', cfg['model'].get('model_name', 'unknown')),
        'seed': cfg['train'].get('seed', 42),
        'config_path': cfg['experiment'].get('model_config_path', ''),
        'best_epoch': best_epoch,
        'recall@10': test_metrics.get('recall@10', ''),
        'ndcg@10': test_metrics.get('ndcg@10', ''),
        'note': 'unified trainer',
    }
    with paths.manifest_csv.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not manifest_exists:
            writer.writeheader()
        writer.writerow(row)


class NegativeSampler:
    def __init__(self, num_items: int, user_seen_items: dict[int, Any], seed: int = 42) -> None:
        self.num_items = int(num_items)
        self.rng = np.random.default_rng(seed)
        self.user_seen = {int(k): set(int(x) for x in v) for k, v in user_seen_items.items()}

    def sample(
        self,
        user_ids: torch.Tensor,
        prefix_item_ids: torch.Tensor,
        target_item_ids: torch.Tensor,
        num_negatives: int,
    ) -> torch.Tensor:
        user_ids_np = user_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        prefix_np = prefix_item_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        target_np = target_item_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        batch_size = len(user_ids_np)
        out = np.zeros((batch_size, num_negatives), dtype=np.int64)

        for i in range(batch_size):
            blocked = set(self.user_seen.get(int(user_ids_np[i]), set()))
            blocked.update(int(x) for x in prefix_np[i].tolist() if x > 0)
            blocked.add(int(target_np[i]))
            filled = 0
            while filled < num_negatives:
                candidate = int(self.rng.integers(1, self.num_items + 1))
                if candidate in blocked:
                    continue
                out[i, filled] = candidate
                filled += 1
        return torch.from_numpy(out)


def create_dataloaders(cfg: dict[str, Any], project_root: Path) -> tuple[DataLoader, DataLoader, DataLoader]:
    data_cfg = cfg['data']
    train_cfg = cfg['train']
    eval_cfg = cfg['eval']
    processed_dir = _resolve_path(project_root, data_cfg['processed_dir'])
    max_seq_len = int(data_cfg.get('max_seq_len', 50))

    train_ds = SequenceDataset(processed_dir / 'train_samples.parquet', max_seq_len=max_seq_len)
    valid_ds = SequenceDataset(processed_dir / 'valid_samples.parquet', max_seq_len=max_seq_len)
    test_ds = SequenceDataset(processed_dir / 'test_samples.parquet', max_seq_len=max_seq_len)

    common = dict(collate_fn=sequence_collate_fn, num_workers=int(train_cfg.get('num_workers', 0)))
    train_loader = DataLoader(train_ds, batch_size=int(train_cfg['batch_size']), shuffle=True, **common)
    eval_batch_size = int(eval_cfg.get('batch_size', train_cfg['batch_size']))
    valid_loader = DataLoader(valid_ds, batch_size=eval_batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, **common)
    return train_loader, valid_loader, test_loader


def build_model(cfg: dict[str, Any], feature_store: FeatureStore) -> SequentialRecommender:
    data_cfg = cfg['data']
    model_cfg = cfg['model']
    return SequentialRecommender(
        num_items=feature_store.num_items,
        max_seq_len=int(data_cfg.get('max_seq_len', 50)),
        d_model=int(model_cfg.get('d_model', 128)),
        text_dim=int(feature_store.text_dim),
        image_dim=int(feature_store.image_dim),
        backbone=str(model_cfg.get('backbone', 'sasrec')),
        num_heads=int(model_cfg.get('num_heads', 2)),
        num_layers=int(model_cfg.get('num_layers', 2)),
        dropout=float(model_cfg.get('dropout', 0.2)),
        num_rating_buckets=int(model_cfg.get('num_rating_buckets', 6)),
        num_time_buckets=int(model_cfg.get('num_time_buckets', 7)),
        use_text=bool(model_cfg.get('use_text', False)),
        use_image=bool(model_cfg.get('use_image', False)),
        use_gate=bool(model_cfg.get('use_gate', False)),
        use_rating=bool(model_cfg.get('use_rating', False)),
        use_time=bool(model_cfg.get('use_time', False)),
    )


def make_grad_scaler(device: torch.device, enabled: bool) -> Any:
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        return torch.amp.autocast(device_type=device.type, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def graph_regularization(
    model: SequentialRecommender,
    feature_store: FeatureStore,
    target_item_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    target_text, target_image, target_gate = feature_store.get_item_features(target_item_ids, device)
    target_emb, _ = model.encode_items(target_item_ids, target_text, target_image, target_gate)

    neighbor_ids, neighbor_weights = feature_store.get_graph_neighbors(target_item_ids, device)
    neighbor_text, neighbor_image, neighbor_gate = feature_store.get_item_features(neighbor_ids, device)
    neighbor_emb, _ = model.encode_items(neighbor_ids, neighbor_text, neighbor_image, neighbor_gate)
    return graph_smoothness_loss(target_emb, neighbor_emb, neighbor_weights)


def train_one_epoch(
    model: SequentialRecommender,
    train_loader: DataLoader,
    feature_store: FeatureStore,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    sampler: NegativeSampler,
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.train()
    train_cfg = cfg['train']
    model_cfg = cfg['model']
    num_negatives = int(train_cfg.get('num_negatives', 50))
    mixed_precision = bool(train_cfg.get('mixed_precision', True)) and device.type == 'cuda'
    lambda_graph = float(train_cfg.get('lambda_graph', 0.0)) if model_cfg.get('use_graph') else 0.0
    grad_clip_norm = float(train_cfg.get('gradient_clip_norm', 1.0))

    total_loss = 0.0
    total_next_loss = 0.0
    total_graph_loss = 0.0
    num_batches = 0

    for batch in train_loader:
        batch_cpu = batch
        batch = {k: v.to(device) for k, v in batch.items()}
        negative_ids = sampler.sample(
            user_ids=batch_cpu['user_id'],
            prefix_item_ids=batch_cpu['prefix_item_ids'],
            target_item_ids=batch_cpu['target_item_id'],
            num_negatives=num_negatives,
        ).to(device)
        candidate_item_ids = torch.cat([batch['target_item_id'].unsqueeze(1), negative_ids], dim=1)

        prefix_text, prefix_image, prefix_gate = feature_store.get_item_features(batch['prefix_item_ids'], device)
        cand_text, cand_image, cand_gate = feature_store.get_item_features(candidate_item_ids, device)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device=device, enabled=mixed_precision):
            user_emb, _ = model.encode_sequence(
                prefix_item_ids=batch['prefix_item_ids'],
                prefix_ratings=batch['prefix_ratings'],
                prefix_timegaps=batch['prefix_timegap_bucket_ids'],
                prefix_text_emb=prefix_text,
                prefix_image_emb=prefix_image,
                prefix_gate_features=prefix_gate,
            )
            scores, _ = model.score_candidates(
                user_emb=user_emb,
                candidate_item_ids=candidate_item_ids,
                candidate_text_emb=cand_text,
                candidate_image_emb=cand_image,
                candidate_gate_features=cand_gate,
            )
            next_loss = sampled_softmax_loss(scores)
            loss = next_loss
            graph_loss_value = torch.tensor(0.0, device=device)
            if lambda_graph > 0.0:
                graph_loss_value = graph_regularization(model, feature_store, batch['target_item_id'], device)
                loss = loss + lambda_graph * graph_loss_value

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach().cpu())
        total_next_loss += float(next_loss.detach().cpu())
        total_graph_loss += float(graph_loss_value.detach().cpu())
        num_batches += 1

    denom = max(1, num_batches)
    return {
        'train_loss': total_loss / denom,
        'train_next_loss': total_next_loss / denom,
        'train_graph_loss': total_graph_loss / denom,
    }


def run_experiment(
    model_config_path: str | Path,
    data_config_override: str | Path | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[2]
    cfg = resolve_experiment_config(model_config_path, data_config_override=data_config_override)
    cfg = infer_model_defaults(cfg)
    paths = build_run_paths(cfg, project_root=project_root)
    dump_yaml(cfg, paths.config_snapshot)

    logger = get_logger(paths.run_name, log_file=str(paths.log_file), reset=True)
    seed = int(cfg['train'].get('seed', 42))
    seed_everything(seed)

    if device_override:
        device = torch.device(device_override)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if device.type == 'cpu':
        cpu_threads = max(1, int(cfg['train'].get('cpu_num_threads', 1)))
        torch.set_num_threads(cpu_threads)
        try:
            torch.set_num_interop_threads(cpu_threads)
        except RuntimeError:
            pass

    logger.info('Starting run: %s', paths.run_name)
    logger.info('Device: %s', device)
    logger.info('Model config: %s', cfg['experiment'].get('model_config_path'))
    logger.info('Data config: %s', cfg['experiment'].get('data_config_path'))

    feature_store = FeatureStore(cfg)
    train_loader, valid_loader, test_loader = create_dataloaders(cfg, project_root=project_root)
    processed_dir = _resolve_path(project_root, cfg['data']['processed_dir'])
    user_seen = load_pickle(processed_dir / 'user_seen_items.pkl')
    neg_sampler = NegativeSampler(feature_store.num_items, user_seen, seed=seed)

    model = build_model(cfg, feature_store).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('Trainable parameters: %s', f'{num_params:,}')

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg['train'].get('lr', 1e-3)),
        weight_decay=float(cfg['train'].get('weight_decay', 1e-5)),
    )
    scaler = make_grad_scaler(device=device, enabled=bool(cfg['train'].get('mixed_precision', True)) and device.type == 'cuda')

    best_epoch = 0
    best_metric = -math.inf
    best_valid_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    epochs_without_improve = 0
    early_stop_metric = str(cfg['train'].get('early_stop_metric', f"ndcg@{cfg['eval'].get('topk', 10)}"))

    for epoch in range(1, int(cfg['train'].get('epochs', 20)) + 1):
        start = time.time()
        train_stats = train_one_epoch(
            model=model,
            train_loader=train_loader,
            feature_store=feature_store,
            optimizer=optimizer,
            scaler=scaler,
            sampler=neg_sampler,
            cfg=cfg,
            device=device,
        )
        valid_metrics = evaluate_model(
            model=model,
            dataloader=valid_loader,
            feature_store=feature_store,
            device=device,
            topk=int(cfg['eval'].get('topk', 10)),
            candidate_chunk_size=int(cfg['eval'].get('candidate_chunk_size', 4096)),
        )
        elapsed = time.time() - start
        row = {'epoch': epoch, 'elapsed_sec': round(elapsed, 2), **train_stats, **valid_metrics}
        history.append(row)
        pd.DataFrame(history).to_csv(paths.history_csv, index=False)

        monitor_value = float(valid_metrics.get(early_stop_metric, float('-inf')))
        logger.info(
            'Epoch %d | loss=%.4f | valid recall@%d=%.4f | valid ndcg@%d=%.4f | %.2fs',
            epoch,
            train_stats['train_loss'],
            int(cfg['eval'].get('topk', 10)),
            valid_metrics.get(f"recall@{cfg['eval'].get('topk', 10)}", 0.0),
            int(cfg['eval'].get('topk', 10)),
            valid_metrics.get(f"ndcg@{cfg['eval'].get('topk', 10)}", 0.0),
            elapsed,
        )

        if monitor_value > best_metric:
            best_metric = monitor_value
            best_epoch = epoch
            epochs_without_improve = 0
            best_valid_metrics = dict(valid_metrics)
            save_json({**valid_metrics, 'best_epoch': best_epoch, 'run_name': paths.run_name}, paths.valid_json)
            torch.save(
                {
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'best_valid_metrics': best_valid_metrics,
                    'config': cfg,
                },
                paths.checkpoint,
            )
            logger.info('New best checkpoint saved at epoch %d', epoch)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= int(cfg['train'].get('patience', 3)):
                logger.info('Early stopping triggered after %d unimproved epochs.', epochs_without_improve)
                break

    checkpoint = torch.load(paths.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = evaluate_model(
        model=model,
        dataloader=test_loader,
        feature_store=feature_store,
        device=device,
        topk=int(cfg['eval'].get('topk', 10)),
        candidate_chunk_size=int(cfg['eval'].get('candidate_chunk_size', 4096)),
    )
    test_payload = {
        **test_metrics,
        'run_name': paths.run_name,
        'best_epoch': best_epoch,
        'best_valid_metric_name': early_stop_metric,
        'best_valid_metric_value': best_metric,
        'num_parameters': num_params,
    }
    save_json(test_payload, paths.test_json)
    append_manifest(paths, cfg, best_epoch=best_epoch, test_metrics=test_metrics)

    logger.info('Best epoch: %d | valid=%s', best_epoch, best_valid_metrics)
    logger.info('Test metrics: %s', test_metrics)
    return {
        'run_name': paths.run_name,
        'best_epoch': best_epoch,
        'best_valid_metrics': best_valid_metrics,
        'test_metrics': test_metrics,
        'history_csv': str(paths.history_csv),
        'checkpoint': str(paths.checkpoint),
        'log_file': str(paths.log_file),
        'config_snapshot': str(paths.config_snapshot),
    }
