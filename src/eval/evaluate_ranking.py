from __future__ import annotations

from typing import Iterable

import numpy as np
import torch

from src.utils.metrics import recall_at_k, ndcg_at_k, mean


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    feature_store,
    device: torch.device,
    topk: int = 10,
    candidate_chunk_size: int = 4096,
) -> dict[str, float]:
    model.eval()
    num_items = int(feature_store.num_items)
    ranks: list[int | None] = []

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        prefix_item_ids = batch['prefix_item_ids']
        prefix_ratings = batch['prefix_ratings']
        prefix_timegaps = batch['prefix_timegap_bucket_ids']
        target_item_ids = batch['target_item_id']

        prefix_text, prefix_image, prefix_gate = feature_store.get_item_features(prefix_item_ids, device)
        user_emb, _ = model.encode_sequence(
            prefix_item_ids=prefix_item_ids,
            prefix_ratings=prefix_ratings,
            prefix_timegaps=prefix_timegaps,
            prefix_text_emb=prefix_text,
            prefix_image_emb=prefix_image,
            prefix_gate_features=prefix_gate,
        )

        target_text, target_image, target_gate = feature_store.get_item_features(target_item_ids.unsqueeze(1), device)
        target_scores, _ = model.score_candidates(
            user_emb=user_emb,
            candidate_item_ids=target_item_ids.unsqueeze(1),
            candidate_text_emb=target_text,
            candidate_image_emb=target_image,
            candidate_gate_features=target_gate,
        )
        target_scores_np = target_scores.squeeze(1).detach().cpu().numpy()
        if not np.isfinite(target_scores_np).all():
            raise RuntimeError(f'Non-finite target scores detected: {target_scores_np}')
        target_ids_np = target_item_ids.detach().cpu().numpy().astype(np.int64, copy=False)

        batch_size = target_item_ids.size(0)
        better_counts = np.zeros((batch_size,), dtype=np.int64)
        seen_sets = [set(int(x) for x in row[row > 0].tolist()) for row in prefix_item_ids.detach().cpu()]

        for start in range(1, num_items + 1, candidate_chunk_size):
            end = min(num_items + 1, start + candidate_chunk_size)
            chunk_ids_cpu = torch.arange(start, end, dtype=torch.long)
            chunk_ids = chunk_ids_cpu.to(device)
            cand_text, cand_image, cand_gate = feature_store.get_item_features(chunk_ids_cpu, device)
            chunk_scores, _ = model.score_candidates(
                user_emb=user_emb,
                candidate_item_ids=chunk_ids,
                candidate_text_emb=cand_text,
                candidate_image_emb=cand_image,
                candidate_gate_features=cand_gate,
            )
            chunk_scores_np = chunk_scores.detach().cpu().numpy()
            if not np.isfinite(chunk_scores_np).all():
                raise RuntimeError('Non-finite candidate scores detected during evaluation.')
            chunk_id_list = chunk_ids_cpu.tolist()
            chunk_ids_np = np.asarray(chunk_id_list, dtype=np.int64)
            position = {item_id: idx for idx, item_id in enumerate(chunk_id_list)}

            for i in range(batch_size):
                row_scores = chunk_scores_np[i].copy()
                invalid_pos: list[int] = []
                for seen_id in seen_sets[i]:
                    pos = position.get(seen_id)
                    if pos is not None:
                        invalid_pos.append(pos)
                target_pos = position.get(int(target_ids_np[i]))
                if target_pos is not None:
                    invalid_pos.append(target_pos)
                if invalid_pos:
                    row_scores[invalid_pos] = -np.inf

                better = row_scores > target_scores_np[i]
                ties = (row_scores == target_scores_np[i]) & (chunk_ids_np < target_ids_np[i])
                better_counts[i] += int(better.sum() + ties.sum())

        for count in better_counts.tolist():
            ranks.append(int(count) + 1)

    return summarize_ranks(ranks, k=topk)


def summarize_ranks(ranks: Iterable[int | None], k: int = 10) -> dict[str, float]:
    ranks = list(ranks)
    return {
        f'recall@{k}': mean(recall_at_k(r, k) for r in ranks),
        f'ndcg@{k}': mean(ndcg_at_k(r, k) for r in ranks),
        'num_users': len(ranks),
    }
