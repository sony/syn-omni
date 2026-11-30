import logging

from typing import Dict, List

import torch
import torch.distributed as dist

from grad_cache import GradCache
from torch import Tensor, nn
from torch.nn import functional as F

from .base_trainer import TevatronTrainer
from .gc_splitter import split_dense_inputs
from .gc_trainer import SimpleContrastiveLoss, get_dense_rep

logger = logging.getLogger(__name__)


class ContrastiveLossWithPreference:

    def __init__(self, temperature: float = 0.02):
        self.temperature = temperature
        self.sim = lambda a, b: torch.matmul(a, b.transpose(0, 1)) / self.temperature

    def __call__(self, x1: Tensor, x2: Tensor, y: Tensor, reduction: str = 'mean') -> Tensor:
        x1_y = self.sim(x1, y)  # NxN similarity matrix
        x2_y = self.sim(x2, y)  # NxN similarity matrix

        # get the diagonal elements (positive pairs)
        pos_x1 = x1_y.diag()
        pos_x2 = x2_y.diag()

        logits = torch.cat([pos_x1.unsqueeze(1), pos_x2.unsqueeze(1)], dim=1)  # Nx2 logits

        # x1 is preferred than x2
        target = torch.zeros(x1.size(0), dtype=torch.long, device=x1.device)

        loss = F.cross_entropy(logits, target, reduction=reduction)
        return loss


class DistributedCompositeContrastiveLoss(nn.Module):

    def __init__(self, scale_loss: bool = True, temperature: float = 0.02):
        super().__init__()
        assert dist.is_initialized(), "Distributed training has not been properly initialized."
        self.simple_contrastive_loss = SimpleContrastiveLoss(temperature)
        self.preference_loss = ContrastiveLossWithPreference(temperature)
        self.losses: dict[str, float] = {}

        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.scale_loss = scale_loss

    def forward(
        self,
        qry: Tensor,
        t_qry: Tensor,
        i_qry: Tensor,
        v_qry: Tensor,
        a_qry: Tensor,
        tgt: Tensor,
        t_tgt: Tensor,
        i_tgt: Tensor,
        v_tgt: Tensor,
        a_tgt: Tensor,
        alpha: float = 0.01,
        beta: float = 0.01,
        query_masks: Tensor = None,
        passage_masks: Tensor = None,
        **kwargs  # options for contrastive loss
    ):
        dist_qry = self.gather_tensor(qry)
        dist_t_qry = self.gather_tensor(t_qry)
        dist_i_qry = self.gather_tensor(i_qry)
        dist_v_qry = self.gather_tensor(v_qry)
        dist_a_qry = self.gather_tensor(a_qry)

        dist_tgt = self.gather_tensor(tgt)
        dist_t_tgt = self.gather_tensor(t_tgt)
        dist_i_tgt = self.gather_tensor(i_tgt)
        dist_v_tgt = self.gather_tensor(v_tgt)
        dist_a_tgt = self.gather_tensor(a_tgt)

        # (global_batch_size, 4)
        assert (query_masks is not None) and (passage_masks is not None)
        dist_qry_masks = self.gather_tensor(query_masks).float()
        dist_tgt_masks = self.gather_tensor(passage_masks).float()

        # symmetric contrastive loss for original query and targets
        q2t = self.simple_contrastive_loss(dist_qry, dist_tgt, **kwargs)
        t2q = self.simple_contrastive_loss(dist_tgt, dist_qry, **kwargs)
        ori_loss = (q2t + t2q) / 2

        # mixing stage for single modality embeddings; (B, 4, dim)
        single_embeds_qry = torch.stack((dist_t_qry, dist_i_qry, dist_v_qry, dist_a_qry), dim=1)
        single_embeds_tgt = torch.stack((dist_t_tgt, dist_i_tgt, dist_v_tgt, dist_a_tgt), dim=1)

        # L2 normalization makes the sum equivalent to averaging before normalization.
        dist_qry_mixed = torch.sum(single_embeds_qry * dist_qry_masks.unsqueeze(-1), dim=1)
        dist_qry_mixed = F.normalize(dist_qry_mixed, p=2, dim=-1)

        dist_tgt_mixed = torch.sum(single_embeds_tgt * dist_tgt_masks.unsqueeze(-1), dim=1)
        dist_tgt_mixed = F.normalize(dist_tgt_mixed, p=2, dim=-1)

        # (B, ); indicates whether a batch item is composed modality
        mask_qry = (dist_qry_masks.sum(dim=1) > 1).float()
        mask_tgt = (dist_tgt_masks.sum(dim=1) > 1).float()

        # the number of composed modality inputs in the batch
        denom_qry = mask_qry.sum().clamp_min(1)
        denom_tgt = mask_tgt.sum().clamp_min(1)

        # pull composed modality embedding to its corresponding normalized mixed embeddings.
        loss_mixed_qry = (
            self.simple_contrastive_loss(dist_qry_mixed, dist_qry, reduction='none') * mask_qry
        ).sum() / denom_qry
        loss_mixed_tgt = (
            self.simple_contrastive_loss(dist_tgt_mixed, dist_tgt, reduction='none') * mask_tgt
        ).sum() / denom_tgt
        mixed_loss = (loss_mixed_qry + loss_mixed_tgt) / 2

        # preference losses: composed modality embeddings should be more close to its target embeds
        # than its each of single modality embedding.
        preference_loss = (
            self.preference_loss(dist_qry, dist_t_qry, dist_tgt, reduction='none') * mask_qry
        ).sum() / denom_qry
        preference_loss += (
            self.preference_loss(dist_qry, dist_i_qry, dist_tgt, reduction='none') * mask_qry
        ).sum() / denom_qry
        preference_loss += (
            self.preference_loss(dist_qry, dist_v_qry, dist_tgt, reduction='none') * mask_qry
        ).sum() / denom_qry
        preference_loss += (
            self.preference_loss(dist_qry, dist_a_qry, dist_tgt, reduction='none') * mask_qry
        ).sum() / denom_qry

        preference_loss += (
            self.preference_loss(dist_tgt, dist_t_tgt, dist_qry, reduction='none') * mask_tgt
        ).sum() / denom_tgt
        preference_loss += (
            self.preference_loss(dist_tgt, dist_i_tgt, dist_qry, reduction='none') * mask_tgt
        ).sum() / denom_tgt
        preference_loss += (
            self.preference_loss(dist_tgt, dist_v_tgt, dist_qry, reduction='none') * mask_tgt
        ).sum() / denom_tgt
        preference_loss += (
            self.preference_loss(dist_tgt, dist_a_tgt, dist_qry, reduction='none') * mask_tgt
        ).sum() / denom_tgt
        preference_loss = preference_loss / 8

        loss = (ori_loss + alpha * mixed_loss + beta * preference_loss) / (1 + alpha + beta)

        if self.scale_loss:
            loss = loss * self.world_size

        # log loss terms for logging
        loss_dict = {
            "ori_loss": ori_loss,
            "pref_loss": preference_loss,
            "mixed_loss": mixed_loss,
            # a ratio of composed modality inputs in a batch
            "composed_ratio_query": mask_qry.mean(),
            "composed_ratio_target": mask_tgt.mean()
        }
        self.losses = {k: v.detach().item() for k, v in loss_dict.items()}

        return loss

    def gather_tensor(self, t):
        gathered = [torch.empty_like(t) for _ in range(self.world_size)]
        dist.all_gather(gathered, t)
        gathered[self.rank] = t
        return torch.cat(gathered, dim=0)


def mca_split_fn(
    model_input_with_key,
    chunk_size: int,
) -> List[Dict[str, Dict[str, torch.Tensor]]]:
    # reuse the 'split_dense_inputs' function by just rearranging the input format.
    """
        Make chunked list of input_dict, given key.

        Input: Tuple[Dict[str, Tensor]]: (input_dict, modality_mapping); key
        Output: List[Dict[str, Tensor]]: [{key: chunk_1}, ... {key: chunk_K}], where
          each chunk_i is also `Dict[str, Tensor]` but chunked version.
    """
    model_input, key = model_input_with_key
    return split_dense_inputs(({key: model_input[0]}, model_input[1]), chunk_size)


class MCAGradCacheTrainer(TevatronTrainer):

    def __init__(self, *args, **kwargs):
        logger.info('Initializing `MCAGradCacheTrainer`...')
        super(MCAGradCacheTrainer, self).__init__(*args, **kwargs)
        assert self.is_ddp
        assert self.args.gc_q_chunk_size == self.args.gc_p_chunk_size
        self.loss_fn = DistributedCompositeContrastiveLoss(temperature=self.model.temperature)

        self.gc = GradCache(
            models=[self.model] * 10,
            chunk_sizes=[self.args.gc_q_chunk_size] * 5 + [self.args.gc_p_chunk_size] * 5,
            loss_fn=self.loss_fn,
            split_input_fn=mca_split_fn,
            get_rep_fn=get_dense_rep,
            fp16=self.args.fp16,
            scaler=self.scaler if self.args.fp16 else None
        )

    def training_step(self, model, inputs, num_items_in_batch: int = None):
        assert self.args.local_rank > -1
        model.train()
        self.gc.models = [model] * 10  # 10 forward passes individually for a modality embedding
        inputs = self._prepare_inputs(inputs)

        # some options for loss
        query_masks = inputs.pop("query_masks", None)
        passage_masks = inputs.pop("passage_masks", None)
        assert (query_masks is not None) and (passage_masks is not None)
        loss_kwargs = {
            "query_masks": query_masks,
            "passage_masks": passage_masks,
            "alpha": self.args.mca_alpha,
            "beta": self.args.mca_beta
        }

        all_inputs_gc = []
        keys = [
            "query_composed", "query_text_only", "query_image_only", "query_video_only",
            "query_audio_only", "passage_composed", "passage_text_only", "passage_image_only",
            "passage_video_only", "passage_audio_only"
        ]

        # All inputs go through the same forward pipeline. but simply follow modeling.encoder to
        # route them to either the query or passage branch.
        for k in keys:
            # key: query or passage for either `query` or `passage` branch in encoder model.
            # the format (`input`, `key`) corresponds to the format in `mca_split_fn` func.
            all_inputs_gc.append((inputs[k], k.split("_")[0]))

        # provide all 10 modality-specific inputs in parallel; but processed to produce each
        #  embedding one by one inside the gc pipeline.
        loss = self.gc(*all_inputs_gc, no_sync_except_last=True, **loss_kwargs)
        self._save_loss(self.loss_fn.losses)

        return loss / self._dist_loss_scale_factor
