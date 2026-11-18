import os
import random
from collections import OrderedDict
from typing import Union, Literal, List, Optional

import numpy as np
from diffusers import T2IAdapter, AutoencoderTiny, ControlNetModel

import torch.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader, ConcatDataset

from toolkit import train_tools
from toolkit.bad_state_guard import BadStatePool
from toolkit.basic import value_map, adain, get_mean_std
from toolkit.clip_vision_adapter import ClipVisionAdapter
from toolkit.config_modules import GenerateImageConfig, FaceIDConfig, DepthConsistencyConfig, SubjectMaskConfig, resolve_batch_loss_specs
from toolkit.data_loader import get_dataloader_datasets
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO, FileItemDTO
from toolkit.dto import DTO
from toolkit.guidance import get_targeted_guidance_loss, get_guidance_loss, GuidanceType, targeted_flow_guidance
from toolkit.image_utils import show_tensors, show_latents
from toolkit.ip_adapter import IPAdapter
from toolkit.custom_adapter import CustomAdapter
from toolkit.memory_management import sync_grad_transfers
from toolkit.print import print_acc
from toolkit.prompt_utils import PromptEmbeds, concat_prompt_embeds
from toolkit.reference_adapter import ReferenceAdapter
from toolkit.stable_diffusion_model import StableDiffusion, BlankNetwork
from toolkit.depth_consistency import cache_depth_gt_embeddings, cache_video_depth_gt_embeddings, DifferentiableDepthEncoder, compute_depth_consistency_loss, decode_wan_x0_to_frames, load_taehv_ltx2, load_taehv_wan21
from toolkit.body_id import cache_body_proportion_embeddings, cache_video_body_proportion_embeddings, DifferentiableBodyProportionEncoder
from toolkit.body_shape import cache_body_shape_embeddings, DifferentiableBodyShapeEncoder
from toolkit.face_id import cache_face_embeddings, cache_video_identity_embeddings
from toolkit.subject_mask import cache_subject_masks
from toolkit.face_id import DifferentiableFaceEncoder, DifferentiableLandmarkEncoder
from toolkit.normal_id import cache_normal_embeddings, DifferentiableNormalEncoder
from toolkit.vae_anchor import cache_vae_anchor_features, VAEAnchorEncoder
from toolkit.train_tools import get_torch_dtype, apply_snr_weight, add_all_snr_to_noise_scheduler, \
    apply_learnable_snr_gos, LearnableSNRGamma, compute_reg_consistency_loss
import gc
import torch
from jobs.process import BaseSDTrainProcess
from torchvision import transforms
from diffusers import EMAModel
import math
from toolkit.train_tools import precondition_model_outputs_flow_match
from toolkit.models.diffusion_feature_extraction import DiffusionFeatureExtractor, load_dfe
from toolkit.util.losses import (
    wavelet_loss,
    stepped_loss,
    band_loss,
    highpass_residual_loss,
    augmentation_restoration_loss,
    pseudo_huber_residual_loss,
    assemble_per_sample_loss,
)
from toolkit.loss_split import resolve_loss_split
from toolkit.latent_perceptual import is_supported_arch
import torch.nn.functional as F
from toolkit.unloader import unload_text_encoder
from PIL import Image
from torchvision.transforms import functional as TF
from toolkit.basic import flush


adapter_transforms = transforms.Compose([
    transforms.ToTensor(),
])


class SDTrainer(BaseSDTrainProcess):

    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        super().__init__(process_id, job, config, **kwargs)
        self.assistant_adapter: Union['T2IAdapter', 'ControlNetModel', None]
        self.do_prior_prediction = False
        self.do_long_prompts = False
        self.do_guided_loss = False
        self.taesd: Optional[AutoencoderTiny] = None

        self._clip_image_embeds_unconditional: Union[List[str], None] = None
        self.negative_prompt_pool: Union[List[str], None] = None
        self.batch_negative_prompt: Union[List[str], None] = None

        self.is_bfloat = self.train_config.dtype == "bfloat16" or self.train_config.dtype == "bf16"

        self.do_grad_scale = True
        if self.is_fine_tuning and self.is_bfloat:
            self.do_grad_scale = False
        if self.adapter_config is not None:
            if self.adapter_config.train:
                self.do_grad_scale = False

        face_id_raw = self.get_conf('face_id', None)
        self.face_id_config: Optional[FaceIDConfig] = FaceIDConfig(**face_id_raw) if face_id_raw is not None else None
        depth_consistency_raw = self.get_conf('depth_consistency', None)
        self.depth_consistency_config: Optional[DepthConsistencyConfig] = (
            DepthConsistencyConfig(**depth_consistency_raw) if depth_consistency_raw is not None else None
        )
        subject_mask_raw = self.get_conf('subject_mask', None)
        self.subject_mask_config: Optional[SubjectMaskConfig] = (
            SubjectMaskConfig(**subject_mask_raw) if subject_mask_raw is not None else None
        )

        # if self.train_config.dtype in ["fp16", "float16"]:
        #     # patch the scaler to allow fp16 training
        #     org_unscale_grads = self.scaler._unscale_grads_
        #     def _unscale_grads_replacer(optimizer, inv_scale, found_inf, allow_fp16):
        #         return org_unscale_grads(optimizer, inv_scale, found_inf, True)
        #     self.scaler._unscale_grads_ = _unscale_grads_replacer

        self.cached_blank_embeds: Optional[PromptEmbeds] = None
        self.cached_trigger_embeds: Optional[PromptEmbeds] = None
        self.diff_output_preservation_embeds: Optional[PromptEmbeds] = None
        # fallback class-only embeds for when the text encoder is unloaded and
        # per item DOP embeds were not cached to disk
        self.cached_dop_class_embeds: Optional[PromptEmbeds] = None
        
        self.dfe: Optional[DiffusionFeatureExtractor] = None
        self.unconditional_embeds = None
        self.bad_state_pool: Optional[BadStatePool] = None
        self.depth_encoder: Optional[DifferentiableDepthEncoder] = None
        self.identity_encoder: Optional[DifferentiableFaceEncoder] = None
        self.landmark_loss_model: Optional[DifferentiableLandmarkEncoder] = None
        self.vae_anchor_encoder: Optional[VAEAnchorEncoder] = None
        self.body_proportion_model: Optional[DifferentiableBodyProportionEncoder] = None
        self.body_shape_model: Optional[DifferentiableBodyShapeEncoder] = None
        self.normal_loss_model: Optional[DifferentiableNormalEncoder] = None
        self.latent_perceptual_model = None
        self._latent_perceptual_import_failed = False
        self._latent_perceptual_unsupported_warned = False
        self._latent_perceptual_shape_warned = False
        self._augmentation_restoration_warned = False
        self._restoration_latent_cache = {}
        self._video_perceptual_decoder = None
        self._dataset_series_key_by_id = {}
        self._dataset_sequence_by_series_key = {}
        self._dataset_label_by_series_key = {}
        next_dataset_seq = 1
        for dataset in self.dataset_configs:
            series_key = self._dataset_series_key(dataset)
            if series_key not in self._dataset_sequence_by_series_key:
                self._dataset_sequence_by_series_key[series_key] = next_dataset_seq
                self._dataset_label_by_series_key[series_key] = self._dataset_label(dataset)
                next_dataset_seq += 1
            dataset_seq = self._dataset_sequence_by_series_key[series_key]
            setattr(dataset, "_aitk_dataset_seq", dataset_seq)
            setattr(dataset, "_aitk_dataset_series_key", series_key)
            self._dataset_series_key_by_id[id(dataset)] = series_key
        self._dataset_sequence_by_id = {
            id(dataset): self._dataset_sequence_by_series_key[self._dataset_series_key_by_id[id(dataset)]]
            for dataset in self.dataset_configs
        }
        
        if self.train_config.diff_output_preservation:
            # datasets can have their own trigger words, the global one is copied to them if not set
            has_dataset_trigger = any(
                dataset.trigger_word is not None for dataset in self.dataset_configs
            )
            if self.trigger_word is None and not has_dataset_trigger:
                raise ValueError("diff_output_preservation requires a trigger_word to be set")
            if self.network_config is None:
                raise ValueError("diff_output_preservation requires a network to be set")
            if self.train_config.train_text_encoder:
                raise ValueError("diff_output_preservation is not supported with train_text_encoder")
        
        if self.train_config.blank_prompt_preservation:
            if self.network_config is None:
                raise ValueError("blank_prompt_preservation requires a network to be set")
        
        if self.train_config.blank_prompt_preservation or self.train_config.diff_output_preservation:
            # always do a prior prediction when doing output preservation
            self.do_prior_prediction = True
        
        # store the loss target for a batch so we can use it in a loss
        self._guidance_loss_target_batch: float = 0.0
        if isinstance(self.train_config.guidance_loss_target, (int, float)):
            self._guidance_loss_target_batch = float(self.train_config.guidance_loss_target)
        elif isinstance(self.train_config.guidance_loss_target, list):
            self._guidance_loss_target_batch = float(self.train_config.guidance_loss_target[0])
        else:
            raise ValueError(f"Unknown guidance loss target type {type(self.train_config.guidance_loss_target)}")


    def before_model_load(self):
        pass

    def _iter_dataset_file_lists(self):
        all_sets = []
        if getattr(self, 'datasets', None) is not None:
            all_sets.extend(self.datasets)
        if getattr(self, 'datasets_reg', None) is not None:
            all_sets.extend(self.datasets_reg)
        for ds in all_sets:
            file_list = getattr(ds, 'file_list', None)
            if file_list:
                yield ds, file_list

    def _is_ideogram_vae(self) -> bool:
        return getattr(self.sd, 'arch', None) == 'ideogram4'

    def _enable_ideogram_decoder_checkpointing(self):
        dec = getattr(self.sd.vae, 'decoder', None)
        if dec is None or getattr(dec, '_aitk_ckpt_patched', False):
            return
        import types
        from torch.utils.checkpoint import checkpoint as _ckpt
        from toolkit.models.v2.vae.flux2_kl import swish as _swish

        def fwd(self_dec, z):
            z = self_dec.post_quant_conv(z)
            upscale_dtype = next(self_dec.up.parameters()).dtype
            h = self_dec.conv_in(z)
            h = _ckpt(self_dec.mid.block_1, h, use_reentrant=False)
            h = _ckpt(self_dec.mid.attn_1, h, use_reentrant=False)
            h = _ckpt(self_dec.mid.block_2, h, use_reentrant=False)
            h = h.to(upscale_dtype)
            for i_level in reversed(range(self_dec.num_resolutions)):
                for i_block in range(self_dec.num_res_blocks + 1):
                    h = _ckpt(self_dec.up[i_level].block[i_block], h, use_reentrant=False)
                    if len(self_dec.up[i_level].attn) > 0:
                        h = _ckpt(self_dec.up[i_level].attn[i_block], h, use_reentrant=False)
                if i_level != 0:
                    h = self_dec.up[i_level].upsample(h)
            h = self_dec.norm_out(h)
            h = _swish(h)
            h = self_dec.conv_out(h)
            return h

        dec.forward = types.MethodType(fwd, dec)
        dec._aitk_ckpt_patched = True
        print_acc("  Ideogram VAE decoder: per-block gradient checkpointing enabled")

    def _prime_perceptual_caches(self):
        if self._is_ideogram_vae():
            self._enable_ideogram_decoder_checkpointing()

        any_face_suppression = any(
            getattr(ds, 'face_suppression_weight', None) is not None
            for ds, _file_list in self._iter_dataset_file_lists()
        )
        any_identity_override = any(
            (getattr(ds, 'identity_loss_weight', None) or 0) > 0
            for ds, _file_list in self._iter_dataset_file_lists()
        )
        any_landmark_override = any(
            (getattr(ds, 'landmark_loss_weight', None) or 0) > 0
            for ds, _file_list in self._iter_dataset_file_lists()
        )
        any_body_prop_override = any(
            (getattr(ds, 'body_proportion_loss_weight', None) or 0) > 0
            for ds, _file_list in self._iter_dataset_file_lists()
        )
        any_body_shape_override = any(
            (getattr(ds, 'body_shape_loss_weight', None) or 0) > 0
            for ds, _file_list in self._iter_dataset_file_lists()
        )
        any_normal_override = any(
            (getattr(ds, 'normal_loss_weight', None) or 0) > 0
            for ds, _file_list in self._iter_dataset_file_lists()
        )
        any_anchor_override = any(
            (getattr(ds, 'vae_anchor_loss_weight', None) or 0) > 0
            for ds, _file_list in self._iter_dataset_file_lists()
        )

        depth_roundtrip_fn = None
        if getattr(self.sd, 'arch', None) == 'ideogram4':
            def _ideogram_vae_roundtrip(arr: torch.Tensor) -> torch.Tensor:
                vae_dtype = getattr(self.sd, 'vae_torch_dtype', get_torch_dtype(self.train_config.dtype))
                img_m1 = (arr * 2.0 - 1.0).to(self.device_torch, dtype=vae_dtype)
                latents = self.sd.encode_images(img_m1, device=self.device_torch, dtype=vae_dtype)
                decoded = self.sd.decode_latents(latents, device=self.device_torch, dtype=vae_dtype)
                return ((decoded.float() + 1.0) * 0.5).clamp(0, 1)

            depth_roundtrip_fn = _ideogram_vae_roundtrip

        if self.subject_mask_config is not None and self.subject_mask_config.enabled:
            preview_dir = os.path.join(self.save_root, 'subject_mask_previews')
            for _ds, file_list in self._iter_dataset_file_lists():
                still_items = [f for f in file_list if not getattr(f, 'is_video', False)]
                if still_items:
                    cache_subject_masks(still_items, self.subject_mask_config, preview_dir=preview_dir)

        if self.face_id_config is not None or any_face_suppression:
            face_cfg = self.face_id_config if self.face_id_config is not None else FaceIDConfig()
            need_face_cache = (
                face_cfg.enabled
                or face_cfg.identity_loss_weight > 0
                or face_cfg.landmark_loss_weight > 0
                or face_cfg.identity_metrics
                or any_face_suppression
                or any_identity_override
                or any_landmark_override
            )
            if need_face_cache:
                for _ds, file_list in self._iter_dataset_file_lists():
                    still_items = [f for f in file_list if not getattr(f, 'is_video', False)]
                    video_items = [f for f in file_list if getattr(f, 'is_video', False)]
                    if still_items:
                        cache_face_embeddings(still_items, face_cfg)
                    if video_items and (face_cfg.identity_loss_weight > 0 or face_cfg.identity_metrics or any_identity_override):
                        cache_video_identity_embeddings(
                            video_items,
                            face_cfg,
                            device=self.device_torch,
                            num_frames=None,
                            arch=str(getattr(self.sd, 'arch', 'wan2.1')),
                            include_images=False,
                        )

            if face_cfg.vae_anchor_loss_weight > 0 or any_anchor_override:
                for _ds, file_list in self._iter_dataset_file_lists():
                    still_items = [f for f in file_list if not getattr(f, 'is_video', False)]
                    if still_items:
                        cache_vae_anchor_features(still_items, face_cfg)

            if face_cfg.body_proportion_loss_weight > 0 or any_body_prop_override:
                for _ds, file_list in self._iter_dataset_file_lists():
                    still_items = [f for f in file_list if not getattr(f, 'is_video', False)]
                    video_items = [f for f in file_list if getattr(f, 'is_video', False)]
                    if still_items:
                        cache_body_proportion_embeddings(still_items, face_cfg)
                    if video_items:
                        cache_video_body_proportion_embeddings(
                            video_items,
                            face_cfg,
                            device=self.device_torch,
                            num_frames=None,
                            include_images=False,
                        )

            if face_cfg.body_shape_loss_weight > 0 or any_body_shape_override:
                for _ds, file_list in self._iter_dataset_file_lists():
                    still_items = [f for f in file_list if not getattr(f, 'is_video', False)]
                    if still_items:
                        cache_body_shape_embeddings(still_items, face_cfg)

            if face_cfg.normal_loss_weight > 0 or any_normal_override:
                for _ds, file_list in self._iter_dataset_file_lists():
                    still_items = [f for f in file_list if not getattr(f, 'is_video', False)]
                    if still_items:
                        cache_normal_embeddings(still_items, face_cfg)

        if self.depth_consistency_config is not None and (
            self.depth_consistency_config.loss_weight > 0 or self.depth_consistency_config.preview_only
        ):
            for _ds, file_list in self._iter_dataset_file_lists():
                still_items = [f for f in file_list if not getattr(f, 'is_video', False)]
                video_items = [f for f in file_list if getattr(f, 'is_video', False)]
                if still_items:
                    cache_depth_gt_embeddings(
                        still_items,
                        self.depth_consistency_config,
                        vae_roundtrip_fn=depth_roundtrip_fn,
                        store_as_single_frame_video=False,
                    )
                if video_items:
                    cache_video_depth_gt_embeddings(
                        video_items,
                        self.depth_consistency_config,
                        device=self.device_torch,
                        num_frames=None,
                    )

    @torch.no_grad()
    def _inject_weight_noise(self) -> None:
        cfg = getattr(self.train_config, 'weight_noise', None)
        if cfg is None or not cfg.enabled:
            return

        mode = str(getattr(cfg, 'mode', 'relative')).lower()
        sigma_base = float(getattr(cfg, 'sigma', 0.0))
        if sigma_base <= 0.0:
            return

        noise_sq = 0.0
        weight_sq = 0.0

        for group in self.optimizer.param_groups:
            for p in group.get('params', []):
                if p is None or p.data is None or p.numel() == 0:
                    continue
                if not getattr(p, '_is_lora', False):
                    continue

                param_data = p.data
                if mode == 'relative':
                    rms = param_data.float().pow(2).mean().sqrt()
                    if not torch.isfinite(rms) or rms.item() == 0.0:
                        continue
                    sigma = sigma_base * float(rms.item())
                elif mode == 'absolute':
                    sigma = sigma_base
                else:
                    continue

                if sigma <= 0.0:
                    continue

                pre_norm = None
                if getattr(cfg, 'bound_norm', False):
                    pre_norm = param_data.float().norm().clamp(min=1e-12)

                noise = torch.randn_like(param_data) * sigma
                param_data.add_(noise)

                if pre_norm is not None:
                    post_norm = param_data.float().norm().clamp(min=1e-12)
                    scale = (pre_norm / post_norm).to(device=param_data.device, dtype=param_data.dtype)
                    param_data.mul_(scale)

                noise_sq += noise.float().pow(2).sum().item()
                weight_sq += param_data.float().pow(2).sum().item()

        log_every = int(getattr(cfg, 'log_every', 0) or 0)
        if log_every > 0 and self.step_num % log_every == 0:
            self.additional_logs['weight_noise_norm'] = float(noise_sq ** 0.5)
            self.additional_logs['weight_norm'] = float(weight_sq ** 0.5)

    def _decode_latents_for_pixel_loss(self, latents: torch.Tensor) -> torch.Tensor:
        if getattr(self.sd, 'arch', None) == 'ideogram4':
            return self.sd.decode_latents(
                latents,
                device=self.device_torch,
                dtype=get_torch_dtype(self.train_config.dtype),
            )
        output = latents / self.sd.vae.config['scaling_factor']
        return self.sd.vae.decode(output).sample

    def _get_video_perceptual_decoder(self):
        if self._video_perceptual_decoder is not None:
            return self._video_perceptual_decoder
        arch = str(getattr(self.sd, 'arch', 'wan2.1'))
        if arch.startswith('ltx'):
            version = '2.3' if '2.3' in arch else '2.0'
            self._video_perceptual_decoder = load_taehv_ltx2(
                device=str(self.device_torch),
                dtype=torch.bfloat16,
                version=version,
            )
        else:
            self._video_perceptual_decoder = load_taehv_wan21(
                device=str(self.device_torch),
                dtype=torch.bfloat16,
            )
        return self._video_perceptual_decoder

    def _decode_video_latents_for_pixel_loss(self, latents: torch.Tensor) -> torch.Tensor:
        if len(latents.shape) != 5:
            raise ValueError(f"Expected 5D video latents, got shape {tuple(latents.shape)}")
        if getattr(self.sd, 'arch', None) == 'ideogram4':
            return self.sd.decode_latents(
                latents,
                device=self.device_torch,
                dtype=get_torch_dtype(self.train_config.dtype),
            )
        decoder = self._get_video_perceptual_decoder()
        return decode_wan_x0_to_frames(latents, decoder)

    @staticmethod
    def _align_temporal_length(seq: torch.Tensor, target_t: int) -> torch.Tensor:
        if seq.shape[0] == target_t:
            return seq
        if target_t <= 0:
            return seq[:0]
        idx = torch.linspace(0, seq.shape[0] - 1, target_t, device=seq.device)
        idx = torch.round(idx).long()
        return seq[idx]

    @staticmethod
    def _has_positive_override(values) -> bool:
        if not values:
            return False
        for v in values:
            if v is not None and float(v) > 0:
                return True
        return False

    def _map_bbox_to_decoded_pixels(self, file_item, bbox, out_h: int, out_w: int):
        if bbox is None:
            return None
        try:
            bbox_vals = bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox)
            x1, y1, x2, y2 = [float(v) for v in bbox_vals]
        except Exception:
            return None

        src_w = float(getattr(file_item, 'width', 0) or 0)
        src_h = float(getattr(file_item, 'height', 0) or 0)
        if src_w <= 1.0 or src_h <= 1.0:
            return None

        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
            x1, x2 = x1 * src_w, x2 * src_w
            y1, y2 = y1 * src_h, y2 * src_h

        if getattr(file_item, 'flip_x', False):
            x1, x2 = src_w - x2, src_w - x1
        if getattr(file_item, 'flip_y', False):
            y1, y2 = src_h - y2, src_h - y1

        scale_w = float(getattr(file_item, 'scale_to_width', src_w) or src_w)
        scale_h = float(getattr(file_item, 'scale_to_height', src_h) or src_h)
        x1 = x1 * (scale_w / src_w)
        x2 = x2 * (scale_w / src_w)
        y1 = y1 * (scale_h / src_h)
        y2 = y2 * (scale_h / src_h)

        crop_x = float(getattr(file_item, 'crop_x', 0) or 0)
        crop_y = float(getattr(file_item, 'crop_y', 0) or 0)
        crop_w = float(getattr(file_item, 'crop_width', scale_w) or scale_w)
        crop_h = float(getattr(file_item, 'crop_height', scale_h) or scale_h)
        if crop_w <= 1.0 or crop_h <= 1.0:
            return None

        x1 -= crop_x
        x2 -= crop_x
        y1 -= crop_y
        y2 -= crop_y

        x1 = max(0.0, min(crop_w, x1))
        x2 = max(0.0, min(crop_w, x2))
        y1 = max(0.0, min(crop_h, y1))
        y2 = max(0.0, min(crop_h, y2))
        if x2 <= x1 or y2 <= y1:
            return None

        sx = float(out_w) / crop_w
        sy = float(out_h) / crop_h
        return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]

    def _compute_depth_aux_loss(
        self,
        noise_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
        loss_split_diff_depth: Optional[torch.Tensor] = None,
        step_is_diffusion: bool = True,
    ) -> torch.Tensor:
        cfg = self.depth_consistency_config
        if cfg is None or (cfg.loss_weight <= 0 and not cfg.preview_only):
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if getattr(batch, 'file_items', None) is None or len(batch.file_items) == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if len(noise_pred.shape) != 4:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.depth_encoder is None:
            self.depth_encoder = DifferentiableDepthEncoder(
                model_id=cfg.model_id,
                input_size=cfg.input_size,
                dtype=get_torch_dtype(self.train_config.dtype),
                device=self.device_torch,
                grad_checkpoint=cfg.grad_checkpoint,
            )

        if self.sd.x0_pred:
            x0_pred = noise_pred
        else:
            tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
            while len(tv.shape) < len(noise_pred.shape):
                tv = tv.unsqueeze(-1)
            tv = torch.clamp(tv, min=0.001)
            x0_pred = noisy_latents - tv * noise_pred

        total_steps = float(self.sd.noise_scheduler.config.num_train_timesteps)
        total_loss = torch.zeros((), device=self.device_torch, dtype=torch.float32)
        used = 0

        for i, file_item in enumerate(batch.file_items):
            gt_depth = file_item.get_depth_gt() if hasattr(file_item, 'get_depth_gt') else None
            if gt_depth is None:
                continue

            w = cfg.loss_weight
            if hasattr(batch, 'depth_loss_weight_list') and i < len(batch.depth_loss_weight_list):
                ds_w = batch.depth_loss_weight_list[i]
                if ds_w is not None:
                    w = float(ds_w)
            if w <= 0:
                continue

            if loss_split_diff_depth is not None and step_is_diffusion and bool(loss_split_diff_depth[i].item()):
                continue

            min_t = cfg.loss_min_t
            max_t = cfg.loss_max_t
            if hasattr(batch, 'depth_loss_min_t_list') and i < len(batch.depth_loss_min_t_list):
                ds_min_t = batch.depth_loss_min_t_list[i]
                if ds_min_t is not None:
                    min_t = float(ds_min_t)
            if hasattr(batch, 'depth_loss_max_t_list') and i < len(batch.depth_loss_max_t_list):
                ds_max_t = batch.depth_loss_max_t_list[i]
                if ds_max_t is not None:
                    max_t = float(ds_max_t)

            t_ratio = float(timesteps[i].detach().float().item() / total_steps)
            if t_ratio < min_t or t_ratio > max_t:
                continue

            x0_i = x0_pred[i:i + 1]
            x0_pixels = self._decode_latents_for_pixel_loss(x0_i)
            x0_pixels = ((x0_pixels.float() + 1.0) * 0.5).clamp(0, 1)
            gt_i = gt_depth.to(self.device_torch)
            if gt_i.dim() == 2:
                gt_i = gt_i.unsqueeze(0)

            mask_i = None
            if cfg.mask_source == 'subject':
                m = getattr(file_item, 'subject_mask', None)
                if m is not None:
                    mask_i = m.to(self.device_torch, dtype=torch.float32)
            elif cfg.mask_source == 'body':
                m = getattr(file_item, 'body_mask', None)
                if m is not None:
                    mask_i = m.to(self.device_torch, dtype=torch.float32)

            loss_i, ssi_i, grad_i, _, _ = compute_depth_consistency_loss(
                self.depth_encoder,
                x0_pixels,
                gt_i,
                mask=mask_i,
                ssi_weight=cfg.ssi_weight,
                grad_weight=cfg.grad_weight,
                grad_scales=cfg.grad_scales,
            )
            total_loss = total_loss + (loss_i * w)
            used += 1
            self.additional_logs['loss/depth_consistency_ssi'] = float(ssi_i.item())
            self.additional_logs['loss/depth_consistency_grad'] = float(grad_i.item())

        if used == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        depth_loss = total_loss / float(used)
        self.additional_logs['loss/depth_consistency'] = float(depth_loss.item())
        return depth_loss

    def _compute_identity_aux_loss(
        self,
        noise_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
    ) -> torch.Tensor:
        cfg = self.face_id_config
        if cfg is None:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if (
            cfg.identity_loss_weight <= 0
            and not cfg.identity_metrics
            and not self._has_positive_override(getattr(batch, 'identity_loss_weight_list', None))
        ):
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if getattr(batch, 'file_items', None) is None or len(batch.file_items) == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if len(noise_pred.shape) not in (4, 5):
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.identity_encoder is None and (
            cfg.identity_loss_weight > 0
            or cfg.identity_metrics
            or self._has_positive_override(getattr(batch, 'identity_loss_weight_list', None))
        ):
            self.identity_encoder = DifferentiableFaceEncoder(model_name=cfg.face_model)
            self.identity_encoder.to(self.device_torch)
            self.identity_encoder.eval()

        if self.sd.x0_pred:
            x0_pred = noise_pred
        else:
            tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
            while len(tv.shape) < len(noise_pred.shape):
                tv = tv.unsqueeze(-1)
            tv = torch.clamp(tv, min=0.001)
            x0_pred = noisy_latents - tv * noise_pred

        total_steps = float(self.sd.noise_scheduler.config.num_train_timesteps)
        total_loss = torch.zeros((), device=self.device_torch, dtype=torch.float32)
        used = 0
        cos_terms: List[torch.Tensor] = []

        for i, file_item in enumerate(batch.file_items):
            ref_embed = None
            if len(noise_pred.shape) == 4:
                ref_embed = getattr(file_item, 'identity_embedding', None)
                if ref_embed is None:
                    continue
                ref_embed = ref_embed.to(self.device_torch, dtype=torch.float32)
                if ref_embed.dim() == 1:
                    ref_embed = ref_embed.unsqueeze(0)
                ref_embed = torch.nn.functional.normalize(ref_embed, p=2, dim=-1)

            min_t = cfg.identity_loss_min_t
            max_t = cfg.identity_loss_max_t
            if hasattr(batch, 'identity_loss_min_t_list') and i < len(batch.identity_loss_min_t_list):
                ds_min_t = batch.identity_loss_min_t_list[i]
                if ds_min_t is not None:
                    min_t = float(ds_min_t)
            if hasattr(batch, 'identity_loss_max_t_list') and i < len(batch.identity_loss_max_t_list):
                ds_max_t = batch.identity_loss_max_t_list[i]
                if ds_max_t is not None:
                    max_t = float(ds_max_t)

            t_ratio = float(timesteps[i].detach().float().item() / total_steps)
            if t_ratio < min_t or t_ratio > max_t:
                continue

            if len(noise_pred.shape) == 5:
                ref_video = getattr(file_item, 'identity_gt_video', None)
                ref_bbox_video = getattr(file_item, 'identity_gt_video_bbox', None)
                ref_valid_video = getattr(file_item, 'identity_gt_video_valid', None)
                if ref_video is None or ref_valid_video is None:
                    continue
                x0_i = x0_pred[i:i + 1]
                x0_pixels = self._decode_video_latents_for_pixel_loss(x0_i)
                x0_pixels = x0_pixels.float().clamp(0, 1)
                if len(x0_pixels.shape) != 5:
                    continue
                frames = x0_pixels[0].permute(1, 0, 2, 3).contiguous()  # (T, 3, H, W)
                pred_t = frames.shape[0]
                ref_video = self._align_temporal_length(ref_video.to(self.device_torch, dtype=torch.float32), pred_t)
                ref_valid_video = self._align_temporal_length(ref_valid_video.to(self.device_torch, dtype=torch.float32), pred_t)
                if ref_bbox_video is not None:
                    ref_bbox_video = self._align_temporal_length(
                        ref_bbox_video.to(self.device_torch, dtype=torch.float32), pred_t
                    )

                valid_idx = torch.where(ref_valid_video > 0.5)[0]
                if valid_idx.numel() == 0:
                    continue
                frames_v = frames[valid_idx]
                ref_embed_v = torch.nn.functional.normalize(ref_video[valid_idx], p=2, dim=-1)
                bboxes_v = None
                if ref_bbox_video is not None:
                    h_px = float(frames_v.shape[-2])
                    w_px = float(frames_v.shape[-1])
                    bboxes_v = []
                    for j in valid_idx.tolist():
                        bb = ref_bbox_video[j]
                        if bb.abs().sum().item() <= 0:
                            bboxes_v.append(None)
                        else:
                            bboxes_v.append([
                                float(bb[0].item() * w_px),
                                float(bb[1].item() * h_px),
                                float(bb[2].item() * w_px),
                                float(bb[3].item() * h_px),
                            ])

                if self.identity_encoder is not None:
                    pred_embed = self.identity_encoder(frames_v, bboxes=bboxes_v).to(torch.float32)
                    pred_embed = torch.nn.functional.normalize(pred_embed, p=2, dim=-1)
                    cos_sim = torch.nn.functional.cosine_similarity(pred_embed, ref_embed_v, dim=-1).mean()
                else:
                    cos_sim = torch.tensor(0.0, device=self.device_torch, dtype=torch.float32)
            else:
                x0_i = x0_pred[i:i + 1]
                x0_pixels = self._decode_latents_for_pixel_loss(x0_i)
                x0_pixels = ((x0_pixels.float() + 1.0) * 0.5).clamp(0, 1)
                mapped_bbox = self._map_bbox_to_decoded_pixels(
                    file_item,
                    getattr(file_item, 'face_bbox', None),
                    int(x0_pixels.shape[-2]),
                    int(x0_pixels.shape[-1]),
                )

                if self.identity_encoder is not None:
                    pred_embed = self.identity_encoder(x0_pixels, bboxes=[mapped_bbox]).to(torch.float32)
                    pred_embed = torch.nn.functional.normalize(pred_embed, p=2, dim=-1)
                    cos_sim = torch.nn.functional.cosine_similarity(pred_embed, ref_embed, dim=-1).mean()
                else:
                    cos_sim = torch.tensor(0.0, device=self.device_torch, dtype=torch.float32)
            cos_terms.append(cos_sim.detach())

            w = cfg.identity_loss_weight
            if hasattr(batch, 'identity_loss_weight_list') and i < len(batch.identity_loss_weight_list):
                ds_w = batch.identity_loss_weight_list[i]
                if ds_w is not None:
                    w = float(ds_w)

            min_cos = cfg.identity_loss_min_cos
            if hasattr(batch, 'identity_loss_min_cos_list') and i < len(batch.identity_loss_min_cos_list):
                ds_min_cos = batch.identity_loss_min_cos_list[i]
                if ds_min_cos is not None:
                    min_cos = float(ds_min_cos)

            if cfg.identity_metrics and w <= 0:
                continue
            if w <= 0:
                continue
            if cos_sim.item() < min_cos:
                continue

            loss_i = (1.0 - cos_sim) * w
            total_loss = total_loss + loss_i
            used += 1

        if cos_terms:
            stacked = torch.stack(cos_terms)
            self.additional_logs['loss/id_sim'] = float(stacked.mean().item())

        if used == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        id_loss = total_loss / float(used)
        self.additional_logs['loss/identity'] = float(id_loss.item())
        return id_loss

    def _compute_vae_anchor_aux_loss(
        self,
        noise_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
    ) -> torch.Tensor:
        cfg = self.face_id_config
        if cfg is None or cfg.vae_anchor_loss_weight <= 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if getattr(batch, 'file_items', None) is None or len(batch.file_items) == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if len(noise_pred.shape) != 4:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.vae_anchor_encoder is None:
            self.vae_anchor_encoder = VAEAnchorEncoder(vae_path=cfg.vae_anchor_model_path)
            self.vae_anchor_encoder.load(
                device=self.device_torch,
                dtype=get_torch_dtype(self.train_config.dtype),
            )

        if self.sd.x0_pred:
            x0_pred = noise_pred
        else:
            tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
            while len(tv.shape) < len(noise_pred.shape):
                tv = tv.unsqueeze(-1)
            tv = torch.clamp(tv, min=0.001)
            x0_pred = noisy_latents - tv * noise_pred

        total_steps = float(self.sd.noise_scheduler.config.num_train_timesteps)
        total_loss = torch.zeros((), device=self.device_torch, dtype=torch.float32)
        used = 0

        for i, file_item in enumerate(batch.file_items):
            ref_features = getattr(file_item, 'vae_anchor_features', None)
            if not ref_features:
                continue

            w = cfg.vae_anchor_loss_weight
            if hasattr(batch, 'vae_anchor_loss_weight_list') and i < len(batch.vae_anchor_loss_weight_list):
                ds_w = batch.vae_anchor_loss_weight_list[i]
                if ds_w is not None:
                    w = float(ds_w)
            if w <= 0:
                continue

            min_t = cfg.vae_anchor_loss_min_t
            max_t = cfg.vae_anchor_loss_max_t
            if hasattr(batch, 'vae_anchor_loss_min_t_list') and i < len(batch.vae_anchor_loss_min_t_list):
                ds_min_t = batch.vae_anchor_loss_min_t_list[i]
                if ds_min_t is not None:
                    min_t = float(ds_min_t)
            if hasattr(batch, 'vae_anchor_loss_max_t_list') and i < len(batch.vae_anchor_loss_max_t_list):
                ds_max_t = batch.vae_anchor_loss_max_t_list[i]
                if ds_max_t is not None:
                    max_t = float(ds_max_t)

            t_ratio = float(timesteps[i].detach().float().item() / total_steps)
            if t_ratio < min_t or t_ratio > max_t:
                continue

            x0_i = x0_pred[i:i + 1]
            x0_pixels = self._decode_latents_for_pixel_loss(x0_i)
            x0_pixels = ((x0_pixels.float() + 1.0) * 0.5).clamp(0, 1)
            x0_m1 = x0_pixels * 2.0 - 1.0

            _, pred_features = self.vae_anchor_encoder.encode_with_features(x0_m1)
            ref_features_device = {
                k: v.to(self.device_torch, dtype=pred_features[k].dtype)
                for k, v in ref_features.items()
                if k in pred_features
            }
            if not ref_features_device:
                continue

            loss_i, per_level = self.vae_anchor_encoder.compute_loss(
                pred_features,
                ref_features_device,
            )
            total_loss = total_loss + (loss_i * w)
            used += 1
            for level_name, level_val in per_level.items():
                self.additional_logs[f'loss/vae_anchor/{level_name}'] = float(level_val)

        if used == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        anchor_loss = total_loss / float(used)
        self.additional_logs['loss/vae_anchor'] = float(anchor_loss.item())
        return anchor_loss

    def _apply_face_suppression(
        self,
        mask_multiplier: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
        latent_h: int,
        latent_w: int,
    ) -> torch.Tensor:
        if len(mask_multiplier.shape) != 4:
            return mask_multiplier
        if getattr(batch, 'file_items', None) is None or len(batch.file_items) == 0:
            return mask_multiplier

        global_w = getattr(self.face_id_config, 'face_suppression_weight', None) if self.face_id_config else None
        global_expand = float(getattr(self.face_id_config, 'face_suppression_expand', 2.0)) if self.face_id_config else 2.0
        global_soft = bool(getattr(self.face_id_config, 'face_suppression_soft', False)) if self.face_id_config else False

        weights = getattr(batch, 'face_suppression_weight_list', None) or [None] * len(batch.file_items)
        expands = getattr(batch, 'face_suppression_expand_list', None) or [None] * len(batch.file_items)
        softs = getattr(batch, 'face_suppression_soft_list', None) or [None] * len(batch.file_items)

        out = mask_multiplier
        for i, file_item in enumerate(batch.file_items):
            fsw = weights[i] if i < len(weights) and weights[i] is not None else global_w
            if fsw is None:
                continue
            fsw = float(fsw)
            if fsw >= 0.999:
                continue

            bbox = getattr(file_item, 'face_bbox', None)
            if bbox is None:
                continue

            fse = expands[i] if i < len(expands) and expands[i] is not None else global_expand
            fss = softs[i] if i < len(softs) and softs[i] is not None else global_soft
            fse = float(fse)
            fss = bool(fss)

            mapped_bbox = self._map_bbox_to_decoded_pixels(file_item, bbox, latent_h, latent_w)
            if mapped_bbox is None:
                continue
            x1, y1, x2, y2 = mapped_bbox
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            bw = max(1.0, (x2 - x1) * fse)
            bh = max(1.0, (y2 - y1) * fse)
            lx1 = int(max(0, min(latent_w, round(cx - 0.5 * bw))))
            ly1 = int(max(0, min(latent_h, round(cy - 0.5 * bh))))
            lx2 = int(max(0, min(latent_w, round(cx + 0.5 * bw))))
            ly2 = int(max(0, min(latent_h, round(cy + 0.5 * bh))))
            if lx2 <= lx1 or ly2 <= ly1:
                continue

            if not fss:
                out[i, :, ly1:ly2, lx1:lx2] = out[i, :, ly1:ly2, lx1:lx2] * fsw
            else:
                yy = torch.arange(latent_h, device=out.device, dtype=out.dtype).view(-1, 1)
                xx = torch.arange(latent_w, device=out.device, dtype=out.dtype).view(1, -1)
                cx_l = 0.5 * (lx1 + lx2)
                cy_l = 0.5 * (ly1 + ly2)
                sx = max(1.0, (lx2 - lx1) / 2.0)
                sy = max(1.0, (ly2 - ly1) / 2.0)
                g = torch.exp(-0.5 * (((xx - cx_l) / sx) ** 2 + ((yy - cy_l) / sy) ** 2))
                damp = 1.0 - (1.0 - fsw) * g
                out[i] = out[i] * damp.unsqueeze(0)

        return out

    def _compute_latent_perceptual_loss(
        self,
        noise_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
    ) -> torch.Tensor:
        if self.train_config.latent_perceptual_loss_weight <= 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if not is_supported_arch(getattr(self.sd, 'arch', '')):
            if not self._latent_perceptual_unsupported_warned:
                self._latent_perceptual_unsupported_warned = True
                print_acc(
                    f"Latent perceptual loss disabled: arch={getattr(self.sd, 'arch', 'unknown')} "
                    "uses a latent layout that E-LatentLPIPS does not support."
                )
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if len(noise_pred.shape) != 4:
            if not self._latent_perceptual_shape_warned:
                self._latent_perceptual_shape_warned = True
                print_acc(
                    "Latent perceptual loss disabled: it only supports 4D image latents, "
                    "but this model predicts video/5D latents."
                )
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.latent_perceptual_model is None and not self._latent_perceptual_import_failed:
            try:
                from elatentlpips import ELatentLPIPS

                encoder_name = getattr(self.train_config, 'latent_perceptual_encoder', 'auto')
                if encoder_name == 'auto':
                    encoder_name = 'flux' if noise_pred.shape[1] >= 16 else 'sdxl'
                self.latent_perceptual_model = ELatentLPIPS(model_type=encoder_name).to(self.device_torch)
                self.latent_perceptual_model.eval()
            except Exception as e:
                self._latent_perceptual_import_failed = True
                print_acc(f"Latent perceptual loss disabled: {e}")
                return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.latent_perceptual_model is None:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        bs = noise_pred.shape[0]
        num_train_ts = float(self.sd.noise_scheduler.config.num_train_timesteps)
        t_01 = (timesteps.float() / num_train_ts).to(noise_pred.device)
        global_min_t = self.train_config.latent_perceptual_loss_min_t
        global_max_t = self.train_config.latent_perceptual_loss_max_t
        min_vals = torch.tensor(
            [v if v is not None else global_min_t for v in batch.latent_perceptual_loss_min_t_list],
            device=t_01.device,
            dtype=t_01.dtype,
        )
        max_vals = torch.tensor(
            [v if v is not None else global_max_t for v in batch.latent_perceptual_loss_max_t_list],
            device=t_01.device,
            dtype=t_01.dtype,
        )
        t_mask = ((t_01 >= min_vals) & (t_01 <= max_vals)).float()
        is_reg_lp = torch.tensor([bool(v) for v in batch.get_is_reg_list()], device=t_01.device, dtype=torch.bool)
        t_mask = t_mask * (~is_reg_lp).float()

        per_sample_weights = torch.full(
            (bs,),
            float(self.train_config.latent_perceptual_loss_weight),
            device=noise_pred.device,
        )
        for idx, w in enumerate(batch.latent_perceptual_loss_weight_list):
            if w is not None:
                per_sample_weights[idx] = float(w)
        sample_weights = t_mask * per_sample_weights
        if sample_weights.sum().item() < 1e-8:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.sd.x0_pred:
            x0_pred = noise_pred
        elif self.sd.is_flow_matching:
            t_expand = t_01.view(-1, 1, 1, 1)
            x0_pred = noisy_latents - t_expand * noise_pred
        else:
            alphas_cumprod = self.sd.noise_scheduler.alphas_cumprod.to(
                device=timesteps.device,
                dtype=noisy_latents.dtype,
            )
            alpha_bar = alphas_cumprod[timesteps.long()].view(-1, 1, 1, 1)
            sqrt_alpha_bar = alpha_bar.sqrt()
            sqrt_one_minus_alpha_bar = (1.0 - alpha_bar).sqrt()
            if getattr(self.sd, 'prediction_type', None) == 'v_prediction':
                x0_pred = sqrt_alpha_bar * noisy_latents - sqrt_one_minus_alpha_bar * noise_pred
            else:
                x0_pred = (noisy_latents - sqrt_one_minus_alpha_bar * noise_pred) / sqrt_alpha_bar.clamp(min=1e-8)

        target_latents = batch.latents.to(noise_pred.device, dtype=noise_pred.dtype).detach()

        x0_for_lp = x0_pred
        tgt_for_lp = target_latents
        ch = x0_for_lp.shape[1]
        if ch > 16 and ch % 4 == 0:
            from einops import rearrange

            z_ch = ch // 4
            x0_for_lp = rearrange(x0_for_lp, "b (c p1 p2) h w -> b c (h p1) (w p2)", c=z_ch, p1=2, p2=2)
            tgt_for_lp = rearrange(tgt_for_lp, "b (c p1 p2) h w -> b c (h p1) (w p2)", c=z_ch, p1=2, p2=2)
        if x0_for_lp.shape[1] > 16:
            x0_for_lp = x0_for_lp[:, :16]
            tgt_for_lp = tgt_for_lp[:, :16]

        lp_loss = self.latent_perceptual_model(
            x0_for_lp.float(),
            tgt_for_lp.float(),
            normalize=False,
            add_l1_loss=True,
            ensembling=False,
        ).view(bs)
        weighted_loss = (lp_loss * sample_weights).mean()
        self.additional_logs['loss/latent_perceptual'] = float(lp_loss.detach().mean().item())
        self.additional_logs['loss/latent_perceptual_applied'] = float(weighted_loss.detach().item())
        return weighted_loss

    def _restoration_cache_key(self, file_item) -> tuple:
        """Stable key for a file item's cached clean-target latent.

        Mirrors the latent cache's preprocessing signature so a change in
        resolution, crop, or flip cannot reuse a stale target.
        """
        info = file_item.get_latent_info_dict()
        dataset_config = getattr(file_item, 'dataset_config', None)
        dataset_key = (
            getattr(dataset_config, 'resolution', None),
            getattr(dataset_config, 'scale', None),
            getattr(dataset_config, 'buckets', None),
            getattr(dataset_config, 'random_crop', None),
            getattr(dataset_config, 'random_scale', None),
        )
        return (
            file_item.path,
            'augmentation_restoration_v1',
            dataset_key,
            tuple(sorted(info.items())),
        )

    def _encode_clean_latents_cached(
        self,
        clean_tensor: torch.Tensor,
        clean_mask: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
        noise_pred: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the clean target once per file item and reuse it.

        The clean target is the pre-augmentation image, so it is stable across
        training steps. Without this cache it would be re-encoded every step,
        which wastes a VAE forward and lets VAE sampling make the target jitter.
        Datasets using random_crop/random_scale fall back to per-step encoding
        because their clean target changes on every load.
        """
        file_items = getattr(batch, 'file_items', None)
        cache_enabled = bool(getattr(self.train_config, 'cache_restoration_targets', True))
        cache = getattr(self, '_restoration_latent_cache', None)
        if cache is None:
            cache = {}
            self._restoration_latent_cache = cache
        if (
            not cache_enabled
            or file_items is None
            or len(file_items) != clean_tensor.shape[0]
            or any(
                not hasattr(file_item, 'path')
                or not hasattr(file_item, 'get_latent_info_dict')
                for file_item in file_items
            )
        ):
            with torch.no_grad():
                return self.sd.encode_images(clean_tensor)

        device = noise_pred.device
        dtype = noise_pred.dtype
        latents = [None] * len(file_items)
        missing_indices = []
        missing_keys = []
        missing_tensors = []

        for index, file_item in enumerate(file_items):
            if float(clean_mask[index]) <= 0:
                # No clean target for this padded slot; the loss weight is zero.
                continue
            dataset_config = getattr(file_item, 'dataset_config', None)
            random_preprocessing = dataset_config is not None and (
                getattr(dataset_config, 'random_crop', False)
                or getattr(dataset_config, 'random_scale', False)
            )
            if random_preprocessing or getattr(file_item, 'augments', None):
                # Random preprocessing changes the target every load.
                missing_indices.append(index)
                missing_keys.append(None)
                missing_tensors.append(clean_tensor[index])
                continue
            key = self._restoration_cache_key(file_item)
            cached = cache.get(key)
            if cached is None:
                missing_indices.append(index)
                missing_keys.append(key)
                missing_tensors.append(clean_tensor[index])
            else:
                latents[index] = cached

        if len(missing_indices) > 0:
            missing_batch = torch.stack(missing_tensors, dim=0)
            with torch.no_grad():
                encoded = self.sd.encode_images(missing_batch)
            if not torch.is_tensor(encoded):
                # The caller warns once for non-tensor encoders.
                return encoded
            encoded = encoded.to(device=device, dtype=dtype).detach()
            for offset, index in enumerate(missing_indices):
                latent = encoded[offset].to('cpu')
                latents[index] = latent
                key = missing_keys[offset]
                if key is not None:
                    cache[key] = latent

        base = next((latent for latent in latents if latent is not None), None)
        if base is None:
            return None
        for index, latent in enumerate(latents):
            if latent is None:
                latents[index] = torch.zeros_like(base)
        return torch.stack(
            [latent.to(device=device, dtype=dtype) for latent in latents],
            dim=0,
        )

    def _compute_augmentation_restoration_loss(
        self,
        noise_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
    ) -> torch.Tensor:
        """Clean-target MSE for augmented inputs.

        The main diffusion loss still targets the augmented image. This term
        additionally asks the x0 prediction to match the unaugmented image, so
        the model learns to see through noise/blur/compression instead of
        reproducing it. Unlike `loss_target: unaugmented`, the target is
        bounded and no sigma^-2 weighting is used.
        """
        global_weight = float(
            getattr(self.train_config, 'augmentation_restoration_loss_weight', 0.0) or 0.0
        )
        weights_list = getattr(batch, 'augmentation_restoration_loss_weight_list', None) or []
        if global_weight <= 0.0 and not any(v is not None and v > 0 for v in weights_list):
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if len(noise_pred.shape) != 4:
            if not self._augmentation_restoration_warned:
                self._augmentation_restoration_warned = True
                print_acc('Augmentation restoration loss disabled: it only supports 4D image latents.')
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        clean_tensor = getattr(batch, 'unaugmented_tensor', None)
        clean_mask = getattr(batch, 'unaugmented_mask', None)
        if clean_tensor is None or clean_mask is None:
            if not self._augmentation_restoration_warned:
                self._augmentation_restoration_warned = True
                print_acc(
                    'Augmentation restoration loss disabled: no dataset has augmentations, '
                    'so there is no clean target to compare against.'
                )
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        bs = noise_pred.shape[0]
        num_train_ts = float(self.sd.noise_scheduler.config.num_train_timesteps)
        t_01 = (timesteps.float() / num_train_ts).to(noise_pred.device)
        global_min_t = float(getattr(self.train_config, 'augmentation_restoration_loss_min_t', 0.0))
        global_max_t = float(getattr(self.train_config, 'augmentation_restoration_loss_max_t', 1.0))

        def _values(list_name: str, fallback):
            values = getattr(batch, list_name, None) or [None] * bs
            return torch.tensor(
                [float(v) if v is not None else fallback for v in values],
                device=t_01.device,
                dtype=t_01.dtype,
            )

        weights = _values('augmentation_restoration_loss_weight_list', global_weight)
        min_vals = _values('augmentation_restoration_loss_min_t_list', global_min_t)
        max_vals = _values('augmentation_restoration_loss_max_t_list', global_max_t)

        t_mask = ((t_01 >= min_vals) & (t_01 <= max_vals)).float()
        sample_weights = t_mask * weights * clean_mask.to(device=t_01.device, dtype=t_01.dtype)
        if sample_weights.sum().item() < 1e-8:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.sd.x0_pred:
            x0_pred = noise_pred
        elif self.sd.is_flow_matching:
            t_expand = t_01.view(-1, 1, 1, 1)
            x0_pred = noisy_latents - t_expand * noise_pred
        else:
            alphas_cumprod = self.sd.noise_scheduler.alphas_cumprod.to(
                device=timesteps.device,
                dtype=noisy_latents.dtype,
            )
            alpha_bar = alphas_cumprod[timesteps.long()].view(-1, 1, 1, 1)
            sqrt_alpha_bar = alpha_bar.sqrt()
            sqrt_one_minus_alpha_bar = (1.0 - alpha_bar).sqrt()
            if getattr(self.sd, 'prediction_type', None) == 'v_prediction':
                x0_pred = sqrt_alpha_bar * noisy_latents - sqrt_one_minus_alpha_bar * noise_pred
            else:
                x0_pred = (noisy_latents - sqrt_one_minus_alpha_bar * noise_pred) / sqrt_alpha_bar.clamp(min=1e-8)

        try:
            clean_latents = self._encode_clean_latents_cached(
                clean_tensor, clean_mask, batch, noise_pred
            )
        except Exception as exc:
            # This is an optional auxiliary loss, so a model-specific VAE
            # failure must not abort the main training step.
            if not self._augmentation_restoration_warned:
                self._augmentation_restoration_warned = True
                print_acc(
                    'Augmentation restoration loss disabled: failed to encode the clean target '
                    f'({type(exc).__name__}: {exc}).'
                )
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if not torch.is_tensor(clean_latents):
            if not self._augmentation_restoration_warned:
                self._augmentation_restoration_warned = True
                print_acc(
                    'Augmentation restoration loss disabled: encode_images returned '
                    f'{type(clean_latents).__name__} instead of a tensor.'
                )
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        clean_latents = clean_latents.to(device=noise_pred.device, dtype=noise_pred.dtype).detach()
        if clean_latents.shape != x0_pred.shape:
            if not self._augmentation_restoration_warned:
                self._augmentation_restoration_warned = True
                print_acc(
                    'Augmentation restoration loss disabled: clean latents '
                    f'{tuple(clean_latents.shape)} do not match the prediction {tuple(x0_pred.shape)}.'
                )
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        loss = augmentation_restoration_loss(x0_pred, clean_latents, sample_weights)
        with torch.no_grad():
            raw_mse = (x0_pred.detach().float() - clean_latents.float()).pow(2).mean()
        self.additional_logs['loss/augmentation_restoration'] = float(raw_mse.item())
        self.additional_logs['loss/augmentation_restoration_applied'] = float(loss.detach().item())
        return loss

    def _compute_body_proportion_aux_loss(
        self,
        noise_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
    ) -> torch.Tensor:
        cfg = self.face_id_config
        if (
            cfg is None
            or (
                cfg.body_proportion_loss_weight <= 0
                and not self._has_positive_override(getattr(batch, 'body_proportion_loss_weight_list', None))
            )
        ):
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        has_image_gt = getattr(batch, 'body_proportion_embedding', None) is not None
        has_video_gt = any(
            getattr(fi, 'body_proportion_gt_video', None) is not None for fi in getattr(batch, 'file_items', [])
        )
        if not has_image_gt and not has_video_gt:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if len(noise_pred.shape) not in (4, 5):
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.body_proportion_model is None:
            self.body_proportion_model = DifferentiableBodyProportionEncoder()
            self.body_proportion_model.to(self.device_torch)
            self.body_proportion_model.eval()

        if self.sd.x0_pred:
            x0_pred = noise_pred
        else:
            tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
            while len(tv.shape) < len(noise_pred.shape):
                tv = tv.unsqueeze(-1)
            tv = torch.clamp(tv, min=0.001)
            x0_pred = noisy_latents - tv * noise_pred

        total_steps = float(self.sd.noise_scheduler.config.num_train_timesteps)
        total_loss = torch.zeros((), device=self.device_torch, dtype=torch.float32)
        used = 0

        ref_bp = None
        if len(noise_pred.shape) == 4 and getattr(batch, 'body_proportion_embedding', None) is not None:
            ref_bp = batch.body_proportion_embedding.to(self.device_torch, dtype=torch.float32)
        for i, file_item in enumerate(batch.file_items):
            if len(noise_pred.shape) == 4:
                if ref_bp is None or i >= ref_bp.shape[0]:
                    continue
                packed = ref_bp[i]
                if packed.abs().sum().item() <= 0:
                    continue
                n = packed.shape[-1] // 2
                ref_ratios = packed[:n].unsqueeze(0)
                ref_vis = packed[n:].unsqueeze(0)

            w = cfg.body_proportion_loss_weight
            if hasattr(batch, 'body_proportion_loss_weight_list') and i < len(batch.body_proportion_loss_weight_list):
                ds_w = batch.body_proportion_loss_weight_list[i]
                if ds_w is not None:
                    w = float(ds_w)
            if w <= 0:
                continue

            min_t = cfg.body_proportion_loss_min_t
            max_t = cfg.body_proportion_loss_max_t
            if hasattr(batch, 'body_proportion_loss_min_t_list') and i < len(batch.body_proportion_loss_min_t_list):
                ds_min_t = batch.body_proportion_loss_min_t_list[i]
                if ds_min_t is not None:
                    min_t = float(ds_min_t)
            if hasattr(batch, 'body_proportion_loss_max_t_list') and i < len(batch.body_proportion_loss_max_t_list):
                ds_max_t = batch.body_proportion_loss_max_t_list[i]
                if ds_max_t is not None:
                    max_t = float(ds_max_t)

            t_ratio = float(timesteps[i].detach().float().item() / total_steps)
            if t_ratio < min_t or t_ratio > max_t:
                continue

            x0_i = x0_pred[i:i + 1]
            if len(noise_pred.shape) == 5:
                ref_video = getattr(file_item, 'body_proportion_gt_video', None)
                if ref_video is None:
                    continue
                ref_video = ref_video.to(self.device_torch, dtype=torch.float32)
                if ref_video.dim() != 2 or ref_video.shape[0] == 0:
                    continue
                n = ref_video.shape[-1] // 2
                if n <= 0:
                    continue

                x0_pixels = self._decode_video_latents_for_pixel_loss(x0_i)
                x0_pixels = x0_pixels.float().clamp(0, 1)
                if len(x0_pixels.shape) != 5:
                    continue
                frames = x0_pixels[0].permute(1, 0, 2, 3).contiguous()  # (T, 3, H, W)
                pred_t = frames.shape[0]
                ref_video = self._align_temporal_length(ref_video, pred_t)
                ref_ratios = ref_video[:, :n]
                ref_vis = ref_video[:, n:]

                gen_ratios, gen_vis = self.body_proportion_model(
                    frames,
                    ref_ratios=None,
                    include_head=getattr(cfg, 'body_proportion_include_head', False),
                )
                vis = torch.min(ref_vis, gen_vis)
                diff = (gen_ratios - ref_ratios).abs() * vis
                base = diff.sum(dim=-1) / vis.sum(dim=-1).clamp(min=1e-6)
                missing = (ref_vis >= 0.5) & (gen_vis < 0.2)
                penalty = missing.float().sum(dim=-1) / (ref_vis >= 0.5).float().sum(dim=-1).clamp(min=1.0)
                frame_loss = base + penalty
                valid_frame = (ref_vis.sum(dim=-1) > 0.01).float()
                sample_loss = (frame_loss * valid_frame).sum() / valid_frame.sum().clamp(min=1.0)
                sample_loss = sample_loss * w
            else:
                x0_pixels = self._decode_latents_for_pixel_loss(x0_i)
                x0_pixels = ((x0_pixels.float() + 1.0) * 0.5).clamp(0, 1)
                gen_ratios, gen_vis = self.body_proportion_model(
                    x0_pixels,
                    ref_ratios=ref_ratios,
                    include_head=getattr(cfg, 'body_proportion_include_head', False),
                )

                vis = torch.min(ref_vis, gen_vis)
                diff = (gen_ratios - ref_ratios).abs() * vis
                base = diff.sum(dim=-1) / vis.sum(dim=-1).clamp(min=1e-6)
                missing = (ref_vis >= 0.5) & (gen_vis < 0.2)
                penalty = missing.float().sum(dim=-1) / (ref_vis >= 0.5).float().sum(dim=-1).clamp(min=1.0)
                sample_loss = (base + penalty).mean() * w

            total_loss = total_loss + sample_loss
            used += 1

        if used == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        bp_loss = total_loss / float(used)
        self.additional_logs['loss/body_proportion'] = float(bp_loss.item())
        return bp_loss

    def _compute_landmark_aux_loss(
        self,
        noise_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
    ) -> torch.Tensor:
        cfg = self.face_id_config
        if (
            cfg is None
            or (
                cfg.landmark_loss_weight <= 0
                and not self._has_positive_override(getattr(batch, 'landmark_loss_weight_list', None))
            )
        ):
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if getattr(batch, 'landmark_embedding', None) is None:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if len(noise_pred.shape) != 4:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.landmark_loss_model is None:
            self.landmark_loss_model = DifferentiableLandmarkEncoder()
            self.landmark_loss_model.to(self.device_torch)
            self.landmark_loss_model.eval()

        if self.sd.x0_pred:
            x0_pred = noise_pred
        else:
            tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
            while len(tv.shape) < len(noise_pred.shape):
                tv = tv.unsqueeze(-1)
            tv = torch.clamp(tv, min=0.001)
            x0_pred = noisy_latents - tv * noise_pred

        ref_landmarks = batch.landmark_embedding.to(self.device_torch, dtype=torch.float32)
        bboxes = getattr(batch, 'face_bboxes', None)
        total_loss = torch.zeros((), device=self.device_torch, dtype=torch.float32)
        used = 0

        for i in range(ref_landmarks.shape[0]):
            if ref_landmarks[i].abs().sum().item() <= 0:
                continue
            w = cfg.landmark_loss_weight
            if hasattr(batch, 'landmark_loss_weight_list') and i < len(batch.landmark_loss_weight_list):
                ds_w = batch.landmark_loss_weight_list[i]
                if ds_w is not None:
                    w = float(ds_w)
            if w <= 0:
                continue
            x0_i = x0_pred[i:i + 1]
            x0_pixels = self._decode_latents_for_pixel_loss(x0_i)
            x0_pixels = ((x0_pixels.float() + 1.0) * 0.5).clamp(0, 1)
            raw_bbox = bboxes[i] if bboxes is not None and i < len(bboxes) else None
            mapped_bbox = self._map_bbox_to_decoded_pixels(
                batch.file_items[i],
                raw_bbox,
                int(x0_pixels.shape[-2]),
                int(x0_pixels.shape[-1]),
            )
            bb = [mapped_bbox]
            pred_lm = self.landmark_loss_model(x0_pixels, bboxes=bb)
            ref_lm = ref_landmarks[i:i + 1]
            lm_loss = torch.nn.functional.l1_loss(pred_lm.float(), ref_lm.float(), reduction='mean')
            total_loss = total_loss + lm_loss * w
            used += 1

        if used == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        out = total_loss / float(used)
        self.additional_logs['loss/landmark'] = float(out.item())
        return out

    def _compute_body_shape_aux_loss(
        self,
        noise_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
    ) -> torch.Tensor:
        cfg = self.face_id_config
        if (
            cfg is None
            or (
                cfg.body_shape_loss_weight <= 0
                and not self._has_positive_override(getattr(batch, 'body_shape_loss_weight_list', None))
            )
        ):
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if getattr(batch, 'body_shape_embedding', None) is None:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if len(noise_pred.shape) != 4:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.body_shape_model is None:
            self.body_shape_model = DifferentiableBodyShapeEncoder()
            self.body_shape_model.to(self.device_torch)
            self.body_shape_model.eval()

        if self.sd.x0_pred:
            x0_pred = noise_pred
        else:
            tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
            while len(tv.shape) < len(noise_pred.shape):
                tv = tv.unsqueeze(-1)
            tv = torch.clamp(tv, min=0.001)
            x0_pred = noisy_latents - tv * noise_pred

        total_steps = float(self.sd.noise_scheduler.config.num_train_timesteps)
        total_loss = torch.zeros((), device=self.device_torch, dtype=torch.float32)
        used = 0
        ref = batch.body_shape_embedding.to(self.device_torch, dtype=torch.float32)
        person_bboxes = getattr(batch, 'person_bboxes', None)

        for i in range(ref.shape[0]):
            if ref[i].abs().sum().item() <= 0:
                continue
            w = cfg.body_shape_loss_weight
            if hasattr(batch, 'body_shape_loss_weight_list') and i < len(batch.body_shape_loss_weight_list):
                ds_w = batch.body_shape_loss_weight_list[i]
                if ds_w is not None:
                    w = float(ds_w)
            if w <= 0:
                continue
            min_t = cfg.body_shape_loss_min_t
            max_t = cfg.body_shape_loss_max_t
            if hasattr(batch, 'body_shape_loss_min_t_list') and i < len(batch.body_shape_loss_min_t_list):
                ds_min_t = batch.body_shape_loss_min_t_list[i]
                if ds_min_t is not None:
                    min_t = float(ds_min_t)
            if hasattr(batch, 'body_shape_loss_max_t_list') and i < len(batch.body_shape_loss_max_t_list):
                ds_max_t = batch.body_shape_loss_max_t_list[i]
                if ds_max_t is not None:
                    max_t = float(ds_max_t)
            t_ratio = float(timesteps[i].detach().float().item() / total_steps)
            if t_ratio < min_t or t_ratio > max_t:
                continue

            x0_i = x0_pred[i:i + 1]
            x0_pixels = self._decode_latents_for_pixel_loss(x0_i)
            x0_pixels = ((x0_pixels.float() + 1.0) * 0.5).clamp(0, 1)
            raw_bbox = person_bboxes[i] if person_bboxes is not None and i < len(person_bboxes) else None
            mapped_bbox = self._map_bbox_to_decoded_pixels(
                batch.file_items[i],
                raw_bbox,
                int(x0_pixels.shape[-2]),
                int(x0_pixels.shape[-1]),
            )
            pred = self.body_shape_model(x0_pixels, person_bboxes=[mapped_bbox]).to(torch.float32)
            ref_i = ref[i:i + 1]
            pred = torch.nn.functional.normalize(pred, p=2, dim=-1)
            ref_i = torch.nn.functional.normalize(ref_i, p=2, dim=-1)
            cos = torch.nn.functional.cosine_similarity(pred, ref_i, dim=-1).mean()
            if cos.item() < float(cfg.body_shape_loss_min_cos):
                continue
            total_loss = total_loss + (1.0 - cos) * w
            used += 1

        if used == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        out = total_loss / float(used)
        self.additional_logs['loss/body_shape'] = float(out.item())
        return out

    def _compute_normal_aux_loss(
        self,
        noise_pred: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: 'DataLoaderBatchDTO',
    ) -> torch.Tensor:
        cfg = self.face_id_config
        if (
            cfg is None
            or (
                cfg.normal_loss_weight <= 0
                and not self._has_positive_override(getattr(batch, 'normal_loss_weight_list', None))
            )
        ):
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if getattr(batch, 'normal_embedding', None) is None:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        if len(noise_pred.shape) != 4:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)

        if self.normal_loss_model is None:
            self.normal_loss_model = DifferentiableNormalEncoder()
            self.normal_loss_model.to(self.device_torch)
            self.normal_loss_model.eval()

        if self.sd.x0_pred:
            x0_pred = noise_pred
        else:
            tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
            while len(tv.shape) < len(noise_pred.shape):
                tv = tv.unsqueeze(-1)
            tv = torch.clamp(tv, min=0.001)
            x0_pred = noisy_latents - tv * noise_pred

        total_steps = float(self.sd.noise_scheduler.config.num_train_timesteps)
        total_loss = torch.zeros((), device=self.device_torch, dtype=torch.float32)
        used = 0
        ref = batch.normal_embedding.to(self.device_torch, dtype=torch.float32)

        for i in range(ref.shape[0]):
            if ref[i].abs().sum().item() <= 0:
                continue
            w = cfg.normal_loss_weight
            if hasattr(batch, 'normal_loss_weight_list') and i < len(batch.normal_loss_weight_list):
                ds_w = batch.normal_loss_weight_list[i]
                if ds_w is not None:
                    w = float(ds_w)
            if w <= 0:
                continue
            min_t = cfg.normal_loss_min_t
            max_t = cfg.normal_loss_max_t
            if hasattr(batch, 'normal_loss_min_t_list') and i < len(batch.normal_loss_min_t_list):
                ds_min_t = batch.normal_loss_min_t_list[i]
                if ds_min_t is not None:
                    min_t = float(ds_min_t)
            if hasattr(batch, 'normal_loss_max_t_list') and i < len(batch.normal_loss_max_t_list):
                ds_max_t = batch.normal_loss_max_t_list[i]
                if ds_max_t is not None:
                    max_t = float(ds_max_t)
            t_ratio = float(timesteps[i].detach().float().item() / total_steps)
            if t_ratio < min_t or t_ratio > max_t:
                continue

            x0_i = x0_pred[i:i + 1]
            x0_pixels = self._decode_latents_for_pixel_loss(x0_i)
            x0_pixels = ((x0_pixels.float() + 1.0) * 0.5).clamp(0, 1)
            pred = self.normal_loss_model(x0_pixels).to(torch.float32)
            ref_i = ref[i:i + 1]
            normal_loss = torch.nn.functional.l1_loss(pred, ref_i, reduction='mean')
            total_loss = total_loss + normal_loss * w
            used += 1

        if used == 0:
            return torch.zeros((), device=self.device_torch, dtype=torch.float32)
        out = total_loss / float(used)
        self.additional_logs['loss/normal'] = float(out.item())
        return out

    def get_batch_target_size(self, batch: 'DataLoaderBatchDTO'):
        # (width, height) of the bucket the batch was cropped to; what the noisy
        # latents will be, so reference sizing can match it
        item = batch.file_items[0]
        width = getattr(item, 'crop_width', None)
        height = getattr(item, 'crop_height', None)
        if width is None or height is None:
            return None
        return (width, height)

    def get_blank_control_image(self):
        # noise instead of a black image so the fallback does not read as a
        # meaningful (solid black) reference
        control_image = torch.rand((1, 3, 224, 224), device=self.sd.device_torch, dtype=self.sd.torch_dtype)
        if self.sd.has_multiple_control_images:
            control_image = [control_image]
        return control_image

    def encode_static_prompt(self, prompt, **kwargs):
        # static embeds (blank/trigger/uncond/DOP class) are always plain text.
        # Some models (edit models) cannot encode a prompt without control images
        # and raise, only then fall back to a blank control image. Real errors
        # surface on the fallback call.
        try:
            return self.sd.encode_prompt(prompt, **kwargs)
        except Exception:
            return self.sd.encode_prompt(prompt, control_images=self.get_blank_control_image(), **kwargs)
    
    def cache_sample_prompts(self):
        if self.train_config.disable_sampling:
            return
        if self.sample_config is not None and self.sample_config.samples is not None and len(self.sample_config.samples) > 0:
            # cache all the samples
            self.sd.sample_prompts_cache = []
            sample_folder = os.path.join(self.save_root, 'samples')
            output_path = os.path.join(sample_folder, 'test.jpg')
            for i in range(len(self.sample_config.prompts)):
                sample_item = self.sample_config.samples[i]
                prompt = self.sample_config.prompts[i]
                
                if self.trigger_word is not None:
                    prompt = self.sd.inject_trigger_into_prompt(
                        prompt, self.trigger_word, add_if_not_present=False
                    )

                # needed so we can autoparse the prompt to handle flags
                gen_img_config = GenerateImageConfig(
                    prompt=prompt, # it will autoparse the prompt
                    width=sample_item.width,
                    height=sample_item.height,
                    negative_prompt=sample_item.neg,
                    output_path=output_path,
                    num_frames=sample_item.num_frames,
                    ctrl_img=sample_item.ctrl_img,
                    ctrl_img_1=sample_item.ctrl_img_1,
                    ctrl_img_2=sample_item.ctrl_img_2,
                    ctrl_img_3=sample_item.ctrl_img_3,
                )
                
                has_control_images = False
                if gen_img_config.ctrl_img is not None or gen_img_config.ctrl_img_1 is not None or gen_img_config.ctrl_img_2 is not None or gen_img_config.ctrl_img_3 is not None:
                    has_control_images = True
                # see if we need to encode the control images
                if self.sd.encode_control_in_text_embeddings and has_control_images:
                    self.sd.prepare_sample_prompt_context(gen_img_config)
                    
                    video_exts = ['.mp4', '.avi', '.mov', '.webm', '.mkv', '.wmv', '.m4v', '.flv']

                    def _is_ctrl_video(pth):
                        return os.path.splitext(str(pth))[1].lower() in video_exts

                    ctrl_img_list = []
                    
                    if gen_img_config.ctrl_img is not None and _is_ctrl_video(gen_img_config.ctrl_img):
                        # control VIDEO: pass the path through; models with
                        # supports_video_control_images handle it in get_prompt_embeds
                        ctrl_img_list.append(str(gen_img_config.ctrl_img))
                    elif gen_img_config.ctrl_img is not None:
                        ctrl_img = Image.open(gen_img_config.ctrl_img).convert("RGB")
                        # convert to 0 to 1 tensor
                        ctrl_img = (
                            TF.to_tensor(ctrl_img)
                            .unsqueeze(0)
                            .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        )
                        ctrl_img_list.append(ctrl_img)
                    
                    if gen_img_config.ctrl_img_1 is not None and _is_ctrl_video(gen_img_config.ctrl_img_1):
                        # control VIDEO: pass the path through; models with
                        # supports_video_control_images handle it in get_prompt_embeds
                        ctrl_img_list.append(str(gen_img_config.ctrl_img_1))
                    elif gen_img_config.ctrl_img_1 is not None:
                        ctrl_img_1 = Image.open(gen_img_config.ctrl_img_1).convert("RGB")
                        # convert to 0 to 1 tensor
                        ctrl_img_1 = (
                            TF.to_tensor(ctrl_img_1)
                            .unsqueeze(0)
                            .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        )
                        ctrl_img_list.append(ctrl_img_1)
                    if gen_img_config.ctrl_img_2 is not None and _is_ctrl_video(gen_img_config.ctrl_img_2):
                        # control VIDEO: pass the path through; models with
                        # supports_video_control_images handle it in get_prompt_embeds
                        ctrl_img_list.append(str(gen_img_config.ctrl_img_2))
                    elif gen_img_config.ctrl_img_2 is not None:
                        ctrl_img_2 = Image.open(gen_img_config.ctrl_img_2).convert("RGB")
                        # convert to 0 to 1 tensor
                        ctrl_img_2 = (
                            TF.to_tensor(ctrl_img_2)
                            .unsqueeze(0)
                            .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        )
                        ctrl_img_list.append(ctrl_img_2)
                    if gen_img_config.ctrl_img_3 is not None and _is_ctrl_video(gen_img_config.ctrl_img_3):
                        # control VIDEO: pass the path through; models with
                        # supports_video_control_images handle it in get_prompt_embeds
                        ctrl_img_list.append(str(gen_img_config.ctrl_img_3))
                    elif gen_img_config.ctrl_img_3 is not None:
                        ctrl_img_3 = Image.open(gen_img_config.ctrl_img_3).convert("RGB")
                        # convert to 0 to 1 tensor
                        ctrl_img_3 = (
                            TF.to_tensor(ctrl_img_3)
                            .unsqueeze(0)
                            .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        )
                        ctrl_img_list.append(ctrl_img_3)
                    
                    if self.sd.has_multiple_control_images:
                        ctrl_img = ctrl_img_list
                    else:
                        ctrl_img = ctrl_img_list[0] if len(ctrl_img_list) > 0 else None
                    
                    
                    target_size = (gen_img_config.width, gen_img_config.height)
                    positive = self.sd.encode_prompt(
                        gen_img_config.prompt,
                        control_images=ctrl_img,
                        target_size=target_size,
                    ).to('cpu')
                    negative = self.sd.encode_prompt(
                        gen_img_config.negative_prompt,
                        control_images=ctrl_img,
                        target_size=target_size,
                    ).to('cpu')
                else:
                    positive = self.sd.encode_prompt(gen_img_config.prompt).to('cpu')
                    negative = self.sd.encode_prompt(gen_img_config.negative_prompt).to('cpu')
                
                self.sd.sample_prompts_cache.append({
                    'conditional': positive,
                    'unconditional': negative
                })
        

    def before_dataset_load(self):
        self._prime_perceptual_caches()
        self.assistant_adapter = None
        # get adapter assistant if one is set
        if self.train_config.adapter_assist_name_or_path is not None:
            adapter_path = self.train_config.adapter_assist_name_or_path

            if self.train_config.adapter_assist_type == "t2i":
                # dont name this adapter since we are not training it
                self.assistant_adapter = T2IAdapter.from_pretrained(
                    adapter_path, torch_dtype=get_torch_dtype(self.train_config.dtype)
                ).to(self.device_torch)
            elif self.train_config.adapter_assist_type == "control_net":
                self.assistant_adapter = ControlNetModel.from_pretrained(
                    adapter_path, torch_dtype=get_torch_dtype(self.train_config.dtype)
                ).to(self.device_torch, dtype=get_torch_dtype(self.train_config.dtype))
            else:
                raise ValueError(f"Unknown adapter assist type {self.train_config.adapter_assist_type}")

            self.assistant_adapter.eval()
            self.assistant_adapter.requires_grad_(False)
            flush()
        if self.train_config.train_turbo and self.train_config.show_turbo_outputs:
            if self.model_config.is_xl:
                self.taesd = AutoencoderTiny.from_pretrained("madebyollin/taesdxl",
                                                             torch_dtype=get_torch_dtype(self.train_config.dtype))
            else:
                self.taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd",
                                                             torch_dtype=get_torch_dtype(self.train_config.dtype))
            self.taesd.to(dtype=get_torch_dtype(self.train_config.dtype), device=self.device_torch)
            self.taesd.eval()
            self.taesd.requires_grad_(False)

    def hook_before_train_loop(self):
        super().hook_before_train_loop()
        if self.is_caching_text_embeddings:
            # make sure model is on cpu for this part so we don't oom.
            self.sd.unet.to('cpu')
        
        # cache unconditional embeds (blank prompt); text-generating models have no text encoder
        if not getattr(self.sd, 'is_llm', False):
            with torch.no_grad():
                self.unconditional_embeds = self.encode_static_prompt(
                    [self.train_config.unconditional_prompt],
                    long_prompts=self.do_long_prompts,
                ).to(
                    self.device_torch,
                    dtype=self.sd.torch_dtype
                ).detach()
        
        if self.train_config.do_prior_divergence:
            self.do_prior_prediction = True
        if getattr(self.sd, 'dopsd_self_ref', False):
            # D-OPSD: the teacher (prior) prediction is the training target
            self.do_prior_prediction = True
        # move vae to device if we did not cache latents
        if self.sd.vae is not None:
            if not self.is_latents_cached:
                self.sd.vae.eval()
                self.sd.vae.to(self.device_torch)
            else:
                # offload it. Already cached
                self.sd.vae.to('cpu')
                flush()
        if self.sd.noise_scheduler is not None:
            add_all_snr_to_noise_scheduler(self.sd.noise_scheduler, self.device_torch)
        if self.adapter is not None:
            self.adapter.to(self.device_torch)

            # check if we have regs and using adapter and caching clip embeddings
            has_reg = self.datasets_reg is not None and len(self.datasets_reg) > 0
            is_caching_clip_embeddings = self.datasets is not None and any([self.datasets[i].cache_clip_vision_to_disk for i in range(len(self.datasets))])

            if has_reg and is_caching_clip_embeddings:
                # we need a list of unconditional clip image embeds from other datasets to handle regs
                unconditional_clip_image_embeds = []
                datasets = get_dataloader_datasets(self.data_loader)
                for i in range(len(datasets)):
                    unconditional_clip_image_embeds += datasets[i].clip_vision_unconditional_cache

                if len(unconditional_clip_image_embeds) == 0:
                    raise ValueError("No unconditional clip image embeds found. This should not happen")

                self._clip_image_embeds_unconditional = unconditional_clip_image_embeds

        if self.train_config.negative_prompt is not None:
            if os.path.exists(self.train_config.negative_prompt):
                with open(self.train_config.negative_prompt, 'r') as f:
                    self.negative_prompt_pool = f.readlines()
                    # remove empty
                    self.negative_prompt_pool = [x.strip() for x in self.negative_prompt_pool if x.strip() != ""]
            else:
                # single prompt
                self.negative_prompt_pool = [self.train_config.negative_prompt]

        # handle unload text encoder
        if self.train_config.unload_text_encoder or self.is_caching_text_embeddings:
            print_acc("Caching embeddings and unloading text encoder")
            with torch.no_grad():
                if self.train_config.train_text_encoder:
                    raise ValueError("Cannot unload text encoder if training text encoder")
                # cache embeddings
                self.sd.text_encoder_to(self.device_torch)
                self.cached_blank_embeds = self.encode_static_prompt("")
                if self.trigger_word is not None:
                    self.cached_trigger_embeds = self.encode_static_prompt(self.trigger_word)
                if self.train_config.diff_output_preservation:
                    self.cached_dop_class_embeds = self.encode_static_prompt(self.train_config.diff_output_preservation_class)
                    self.diff_output_preservation_embeds = self.cached_dop_class_embeds
                
                self.cache_sample_prompts()
                
                print_acc("\n***** UNLOADING TEXT ENCODER *****")
                if self.is_caching_text_embeddings:
                    print_acc("Embeddings cached to disk. We dont need the text encoder anymore")
                else:
                    print_acc("This will train only with a blank prompt or trigger word, if set")
                    print_acc("If this is not what you want, remove the unload_text_encoder flag")
                print_acc("***********************************")
                print_acc("")

                # unload the text encoder
                if self.is_caching_text_embeddings:
                    unload_text_encoder(self.sd)
                else:
                    # todo once every model is tested to work, unload properly. Though, this will all be merged into one thing.
                    # keep legacy usage for now. 
                    self.sd.text_encoder_to("cpu")
                flush()
        
        if self.train_config.blank_prompt_preservation and self.cached_blank_embeds is None:
            # make sure we have this if not unloading
            self.cached_blank_embeds = self.sd.encode_prompt("").to(
                self.device_torch,
                dtype=self.sd.torch_dtype
            ).detach()
        
        if self.train_config.diffusion_feature_extractor_path is not None:
            vae = self.sd.vae
            # if not (self.model_config.arch in ["flux"]) or self.sd.vae.__class__.__name__ == "AutoencoderPixelMixer":
            #     vae = self.sd.vae
            self.dfe = load_dfe(
                self.train_config.diffusion_feature_extractor_path, 
                vae=vae,
                sd=self.sd
            )
            self.dfe.to(self.device_torch)
            if hasattr(self.dfe, 'vision_encoder'):
                # must be set to train for gradient checkpointing to work
                self.dfe.vision_encoder.train()
                self.dfe.vision_encoder.gradient_checkpointing = True
            elif hasattr(self.dfe, 'model'):
                if hasattr(self.dfe.model, 'enable_gradient_checkpointing'): 
                    self.dfe.model.train()
                    self.dfe.model.enable_gradient_checkpointing()
                if hasattr(self.dfe.model, 'gradient_checkpointing_enable'): 
                    self.dfe.model.train()
                    self.dfe.model.gradient_checkpointing_enable()
                elif hasattr(self.dfe.model, 'gradient_checkpointing'):
                    self.dfe.model.train()
                    self.dfe.model.gradient_checkpointing = True
                else:
                    print_acc("Warning: Could not enable gradient checkpointing on diffusion feature extractor model.")
            else:
                self.dfe.eval()
                
            # enable gradient checkpointing on the vae
            if vae is not None and self.train_config.gradient_checkpointing:
                try:
                    vae.enable_gradient_checkpointing()
                    vae.train()
                except:
                    pass


    def process_output_for_turbo(self, pred, noisy_latents, timesteps, noise, batch):
        # to process turbo learning, we make one big step from our current timestep to the end
        # we then denoise the prediction on that remaining step and target our loss to our target latents
        # this currently only works on euler_a (that I know of). Would work on others, but needs to be coded to do so.
        # needs to be done on each item in batch as they may all have different timesteps
        batch_size = pred.shape[0]
        pred_chunks = torch.chunk(pred, batch_size, dim=0)
        noisy_latents_chunks = torch.chunk(noisy_latents, batch_size, dim=0)
        timesteps_chunks = torch.chunk(timesteps, batch_size, dim=0)
        latent_chunks = torch.chunk(batch.latents, batch_size, dim=0)
        noise_chunks = torch.chunk(noise, batch_size, dim=0)

        with torch.no_grad():
            # set the timesteps to 1000 so we can capture them to calculate the sigmas
            self.sd.noise_scheduler.set_timesteps(
                self.sd.noise_scheduler.config.num_train_timesteps,
                device=self.device_torch
            )
            train_timesteps = self.sd.noise_scheduler.timesteps.clone().detach()

            train_sigmas = self.sd.noise_scheduler.sigmas.clone().detach()

            # set the scheduler to one timestep, we build the step and sigmas for each item in batch for the partial step
            self.sd.noise_scheduler.set_timesteps(
                1,
                device=self.device_torch
            )

        denoised_pred_chunks = []
        target_pred_chunks = []

        for i in range(batch_size):
            pred_item = pred_chunks[i]
            noisy_latents_item = noisy_latents_chunks[i]
            timesteps_item = timesteps_chunks[i]
            latents_item = latent_chunks[i]
            noise_item = noise_chunks[i]
            with torch.no_grad():
                timestep_idx = [(train_timesteps == t).nonzero().item() for t in timesteps_item][0]
                single_step_timestep_schedule = [timesteps_item.squeeze().item()]
                # extract the sigma idx for our midpoint timestep
                sigmas = train_sigmas[timestep_idx:timestep_idx + 1].to(self.device_torch)

                end_sigma_idx = random.randint(timestep_idx, len(train_sigmas) - 1)
                end_sigma = train_sigmas[end_sigma_idx:end_sigma_idx + 1].to(self.device_torch)

                # add noise to our target

                # build the big sigma step. The to step will now be to 0 giving it a full remaining denoising half step
                # self.sd.noise_scheduler.sigmas = torch.cat([sigmas, torch.zeros_like(sigmas)]).detach()
                self.sd.noise_scheduler.sigmas = torch.cat([sigmas, end_sigma]).detach()
                # set our single timstep
                self.sd.noise_scheduler.timesteps = torch.from_numpy(
                    np.array(single_step_timestep_schedule, dtype=np.float32)
                ).to(device=self.device_torch)

                # set the step index to None so it will be recalculated on first step
                self.sd.noise_scheduler._step_index = None

            denoised_latent = self.sd.noise_scheduler.step(
                pred_item, timesteps_item, noisy_latents_item.detach(), return_dict=False
            )[0]

            residual_noise = (noise_item * end_sigma.flatten()).detach().to(self.device_torch, dtype=get_torch_dtype(
                self.train_config.dtype))
            # remove the residual noise from the denoised latents. Output should be a clean prediction (theoretically)
            denoised_latent = denoised_latent - residual_noise

            denoised_pred_chunks.append(denoised_latent)

        denoised_latents = torch.cat(denoised_pred_chunks, dim=0)
        # set the scheduler back to the original timesteps
        self.sd.noise_scheduler.set_timesteps(
            self.sd.noise_scheduler.config.num_train_timesteps,
            device=self.device_torch
        )

        output = self._decode_latents_for_pixel_loss(denoised_latents)

        if self.train_config.show_turbo_outputs:
            # since we are completely denoising, we can show them here
            with torch.no_grad():
                show_tensors(output)

        # we return our big partial step denoised latents as our pred and our untouched latents as our target.
        # you can do mse against the two here  or run the denoised through the vae for pixel space loss against the
        # input tensor images.

        return output, batch.tensor.to(self.device_torch, dtype=get_torch_dtype(self.train_config.dtype))

    def resolve_loss_specs(self, batch, batch_size: int):
        """The (loss_type, loss_highpass_bands) this batch's samples train with.

        A batch normally holds one dataset (batches are built inside each dataset
        when buckets are on, and reg / non-reg use separate loaders), but pooled
        datasets and buckets-off runs mix them, so this resolves per sample. That
        is what lets two datasets in one batch use different metrics without
        forcing batch_size 1.
        """
        return resolve_batch_loss_specs(
            getattr(batch, 'file_items', None), self.train_config, batch_size
        )

    def compute_diffusion_loss(
            self,
            loss_type: str,
            pred,
            target,
            timesteps,
            batch,
            noise,
            noisy_latents,
    ):
        """The residual loss for one metric type, elementwise per sample.

        Split out of calculate_loss so the per-dataset dispatch can call it on a
        slice of the batch. The batch-level metrics (wavelet, band, stepped) stay
        here because they need the rest of the batch DTO; a dataset may not select
        them, but the global loss type still can.
        """
        if loss_type == "pseudo_huber":
            sigma_scale = self.train_config.loss_pseudo_huber_sigma_scale
            sigma = None
            if sigma_scale > 0.0:
                sigma = self.loss_sigma_from_timesteps(timesteps)
                if sigma.numel() != pred.shape[0]:
                    # an unexpected batch shape (some adapters double the
                    # latents); fall back to the fixed delta rather than
                    # failing a training run over an experimental knob
                    sigma = None
            return pseudo_huber_residual_loss(
                pred,
                target,
                delta=self.train_config.loss_pseudo_huber_delta,
                sigma=sigma,
                sigma_scale=sigma_scale,
            )
        if loss_type == "mae":
            return torch.nn.functional.l1_loss(pred.float(), target.float(), reduction="none")
        if loss_type == "wavelet":
            return wavelet_loss(pred, batch.latents, noise)
        if loss_type == "band":
            # per-sample frequency-weighted MSE: bands the noise has buried at this t drop out
            return band_loss(
                pred, target, batch.latents, noise, timesteps,
                self.sd.is_flow_matching, self.sd.noise_scheduler,
            )
        if loss_type == "stepped":
            # the way this loss works, it is low, increase it to match predictable LR effects
            return stepped_loss(
                pred, batch.latents, noise, noisy_latents, timesteps,
                self.sd.noise_scheduler,
            ) * 10.0
        return torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="none")

    def compute_mixed_diffusion_loss(self, loss_specs, pred, target, timesteps):
        """Apply each sample's own metric and assemble one per-sample loss tensor.

        The batch is only reduced to a scalar by the caller's ``.mean()``, so each
        group is computed on its own slice and written back into place.

        The batch mean weights by loss magnitude, not sample count: mixing MSE
        with Pseudo-Huber at a small delta makes the Pseudo-Huber samples
        contribute less per step. loss_multiplier is the per-dataset lever for
        that, and the UI audit reports when it matters.
        """
        loss, bands_used = assemble_per_sample_loss(
            loss_specs,
            pred,
            target,
            timesteps,
            lambda loss_type, pred_slice, target_slice, ts_slice: self.compute_diffusion_loss(
                loss_type, pred_slice, target_slice, ts_slice, None, None, None
            ),
        )
        if bands_used > 0:
            self.additional_logs['loss/highpass_bands'] = bands_used
        return loss

    def loss_sigma_from_timesteps(self, timesteps) -> torch.Tensor:
        """Map timesteps to a per-sample noise fraction in [0, 1] (0 = clean,
        1 = pure noise). Used by loss shapes that vary with the noise level,
        such as the sigma-scaled pseudo-Huber delta."""
        ts = timesteps.to(self.device_torch).float().flatten()
        if self.sd.is_flow_matching:
            return (ts / 1000.0).clamp(0.0, 1.0)
        ac = self.sd.noise_scheduler.alphas_cumprod.to(
            self.device_torch, torch.float32
        )
        ac_t = ac[ts.long().clamp(0, ac.shape[0] - 1)]
        return (1.0 - ac_t).clamp(0.0, 1.0).sqrt()

    # you can expand these in a child class to make customization easier
    def calculate_loss(
            self,
            noise_pred: torch.Tensor,
            noise: torch.Tensor,
            noisy_latents: torch.Tensor,
            timesteps: torch.Tensor,
            batch: 'DataLoaderBatchDTO',
            mask_multiplier: Union[torch.Tensor, float] = 1.0,
            prior_pred: Union[torch.Tensor, None] = None,
            **kwargs
    ):
        loss_target = self.train_config.loss_target
        # Cleared every call so the per-dataset log can never read a previous
        # step's vector; only the path that reduces the residual fills it in.
        self._step_per_sample_loss = None
        self._step_loss_specs = None
        loss_specs = None
        is_reg_list = batch.get_is_reg_list()
        is_reg = any(is_reg_list)
        is_reg_per_sample = torch.tensor(
            [bool(v) for v in is_reg_list],
            device=self.device_torch,
            dtype=torch.bool,
        )

        split_list_raw = getattr(batch, 'loss_split_list', None) or [None] * is_reg_per_sample.shape[0]
        global_split = getattr(self.train_config, 'loss_split', None)
        global_split_explicit = bool(getattr(self.train_config, '_loss_split_explicit', False))
        global_depth_weight = (
            float(self.depth_consistency_config.loss_weight)
            if self.depth_consistency_config is not None
            else 0.0
        )
        per_sample_depth_weight = getattr(batch, 'depth_loss_weight_list', None)

        def _effective_depth_weight(i: int) -> float:
            if per_sample_depth_weight is not None and i < len(per_sample_depth_weight):
                ds_w = per_sample_depth_weight[i]
                if ds_w is not None:
                    return float(ds_w)
            return global_depth_weight

        split_list = [
            resolve_loss_split(
                ds_value=v,
                global_value=global_split,
                global_explicit=global_split_explicit,
                effective_depth_weight=_effective_depth_weight(i),
            )
            for i, v in enumerate(split_list_raw)
        ]
        loss_split_diff_depth = torch.tensor(
            [s == 'diffusion_depth' for s in split_list],
            device=self.device_torch,
            dtype=torch.bool,
        )
        step_is_diffusion = (self.step_num % 2 == 0)
        additional_loss = 0.0

        prior_mask_multiplier = None
        target_mask_multiplier = None
        dtype = get_torch_dtype(self.train_config.dtype)

        # joint audio models return a DTO: video pred as the tensor, the audio
        # pred and its target riding as extras on each pass's own prediction.
        # Grab them before any math rebinds noise_pred to a plain tensor.
        audio_pred = noise_pred.get('audio') if isinstance(noise_pred, DTO) else None
        audio_target = noise_pred.get('audio_target') if isinstance(noise_pred, DTO) else None
        audio_sigma = noise_pred.get('audio_sigma') if isinstance(noise_pred, DTO) else None

        has_mask = batch.mask_tensor is not None

        with torch.no_grad():
            loss_multiplier = torch.tensor(batch.loss_multiplier_list).to(self.device_torch, dtype=torch.float32)
            if loss_split_diff_depth.any() and (not step_is_diffusion):
                split_gate = (~loss_split_diff_depth).to(loss_multiplier.device, dtype=loss_multiplier.dtype)
                loss_multiplier = loss_multiplier * split_gate

        if self.train_config.match_noise_norm:
            # match the norm of the noise
            noise_norm = torch.linalg.vector_norm(noise, ord=2, dim=(1, 2, 3), keepdim=True)
            noise_pred_norm = torch.linalg.vector_norm(noise_pred, ord=2, dim=(1, 2, 3), keepdim=True)
            noise_pred = noise_pred * (noise_norm / noise_pred_norm)

        if self.train_config.pred_scaler != 1.0:
            noise_pred = noise_pred * self.train_config.pred_scaler

        target = None
        dopsd_normal_target = None

        if self.train_config.target_noise_multiplier != 1.0:
            noise = noise * self.train_config.target_noise_multiplier

        if self.train_config.correct_pred_norm or (self.train_config.inverted_mask_prior and prior_pred is not None and has_mask):
            if self.train_config.correct_pred_norm and not is_reg:
                with torch.no_grad():
                    # this only works if doing a prior pred
                    if prior_pred is not None:
                        prior_mean = prior_pred.mean([2,3], keepdim=True)
                        prior_std = prior_pred.std([2,3], keepdim=True)
                        noise_mean = noise_pred.mean([2,3], keepdim=True)
                        noise_std = noise_pred.std([2,3], keepdim=True)

                        mean_adjust = prior_mean - noise_mean
                        std_adjust = prior_std - noise_std

                        mean_adjust = mean_adjust * self.train_config.correct_pred_norm_multiplier
                        std_adjust = std_adjust * self.train_config.correct_pred_norm_multiplier

                        target_mean = noise_mean + mean_adjust
                        target_std = noise_std + std_adjust

                        eps = 1e-5
                        # match the noise to the prior
                        noise = (noise - noise_mean) / (noise_std + eps)
                        noise = noise * (target_std + eps) + target_mean
                        noise = noise.detach()

            if self.train_config.inverted_mask_prior and prior_pred is not None and has_mask:
                assert not self.train_config.train_turbo
                with torch.no_grad():
                    prior_mask = batch.mask_tensor.to(self.device_torch, dtype=dtype)
                    if len(noise_pred.shape) == 5:
                        # video B,C,T,H,W
                        lat_height = batch.latents.shape[3]
                        lat_width = batch.latents.shape[4]
                    else: 
                        lat_height = batch.latents.shape[2]
                        lat_width = batch.latents.shape[3]
                    # resize to size of noise_pred
                    prior_mask = torch.nn.functional.interpolate(prior_mask, size=(lat_height, lat_width), mode='bicubic')
                    # stack first channel to match channels of noise_pred
                    prior_mask = torch.cat([prior_mask[:1]] * noise_pred.shape[1], dim=1)
                    
                    if len(noise_pred.shape) == 5:
                        prior_mask = prior_mask.unsqueeze(2)  # add time dimension back for video
                        prior_mask = prior_mask.repeat(1, 1, noise_pred.shape[2], 1, 1) 

                    prior_mask_multiplier = 1.0 - prior_mask
                    
                    # scale so it is a mean of 1
                    prior_mask_multiplier = prior_mask_multiplier / prior_mask_multiplier.mean()
                if hasattr(self.sd, 'get_loss_target'):
                    target = self.sd.get_loss_target(
                        noise=noise, 
                        batch=batch, 
                        timesteps=timesteps,
                    ).detach()
                elif self.sd.is_flow_matching:
                    target = (noise - batch.latents).detach()
                else:
                    target = noise
        elif prior_pred is not None and not self.train_config.do_prior_divergence:
            assert not self.train_config.train_turbo
            # matching adapter prediction
            target = prior_pred
            if getattr(self.sd, 'dopsd_self_ref', False):
                if isinstance(prior_pred, DTO) and prior_pred.get('audio') is not None:
                    # the teacher's audio prediction is the audio target too
                    audio_target = prior_pred.get('audio').detach()
                # D-OPSD bleed: also train against the normal (non-teacher) target
                if hasattr(self.sd, 'get_loss_target'):
                    dopsd_normal_target = self.sd.get_loss_target(
                        noise=noise,
                        batch=batch,
                        timesteps=timesteps,
                    ).detach()
                elif self.sd.is_flow_matching:
                    dopsd_normal_target = (noise - batch.latents).detach()
                else:
                    dopsd_normal_target = noise
        elif self.sd.prediction_type == 'v_prediction':
            # v-parameterization training
            target = self.sd.noise_scheduler.get_velocity(batch.tensor, noise, timesteps)
        elif self.train_config.do_signal_amplification:
            if not self.sd.is_flow_matching:
                raise ValueError("Signal amplification is only supported for flow matching models")
            with torch.no_grad():
                nas = 1.0 - (timesteps / 1000).to(noise.device, dtype=noise.dtype)
                nas = nas * self.train_config.signal_amplification_strength
                while len(nas.shape) < len(noise.shape):
                    nas = nas.unsqueeze(-1)
                aug = batch.latents * nas
                target = noise - (batch.latents + aug)
                target = target.detach()
        elif hasattr(self.sd, 'get_loss_target'):
            target = self.sd.get_loss_target(
                noise=noise, 
                batch=batch, 
                timesteps=timesteps,
            ).detach()
            
        elif self.sd.is_flow_matching:
            # forward ODE
            target = (noise - batch.latents).detach()
            # reverse ODE
            # target = (batch.latents - noise).detach()
        else:
            target = noise
            
        if self.dfe is not None:
            if self.dfe.version == 1:
                model = self.sd
                if model is not None and hasattr(model, 'get_stepped_pred'):
                    stepped_latents = model.get_stepped_pred(noise_pred, noise)
                else:
                    # stepped_latents = noise - noise_pred
                    # first we step the scheduler from current timestep to the very end for a full denoise
                    bs = noise_pred.shape[0]
                    noise_pred_chunks = torch.chunk(noise_pred, bs)
                    timestep_chunks = torch.chunk(timesteps, bs)
                    noisy_latent_chunks = torch.chunk(noisy_latents, bs)
                    stepped_chunks = []
                    for idx in range(bs):
                        model_output = noise_pred_chunks[idx]
                        timestep = timestep_chunks[idx]
                        self.sd.noise_scheduler._step_index = None
                        self.sd.noise_scheduler._init_step_index(timestep)
                        sample = noisy_latent_chunks[idx].to(torch.float32)
                        
                        sigma = self.sd.noise_scheduler.sigmas[self.sd.noise_scheduler.step_index]
                        sigma_next = self.sd.noise_scheduler.sigmas[-1] # use last sigma for final step
                        prev_sample = sample + (sigma_next - sigma) * model_output
                        stepped_chunks.append(prev_sample)
                    
                    stepped_latents = torch.cat(stepped_chunks, dim=0)
                    
                stepped_latents = stepped_latents.to(self.sd.vae.device, dtype=self.sd.vae.dtype)
                sl = stepped_latents
                if len(sl.shape) == 5:
                    # video B,C,T,H,W
                    sl = sl.permute(0, 2, 1, 3, 4)  # B,T,C,H,W
                    b, t, c, h, w = sl.shape
                    sl = sl.reshape(b * t, c, h, w)
                pred_features = self.dfe(sl.float())
                with torch.no_grad():
                    bl = batch.latents
                    bl = bl.to(self.sd.vae.device)
                    if len(bl.shape) == 5:
                        # video B,C,T,H,W
                        bl = bl.permute(0, 2, 1, 3, 4)  # B,T,C,H,W
                        b, t, c, h, w = bl.shape
                        bl = bl.reshape(b * t, c, h, w)
                    target_features = self.dfe(bl.float())
                    # scale dfe so it is weaker at higher noise levels
                    dfe_scaler = 1 - (timesteps.float() / 1000.0).view(-1, 1, 1, 1).to(self.device_torch)
                
                dfe_loss = torch.nn.functional.mse_loss(pred_features, target_features, reduction="none") * \
                    self.train_config.diffusion_feature_extractor_weight * dfe_scaler
                additional_loss += dfe_loss.mean()
            elif self.dfe.version == 2:
                # version 2
                # do diffusion feature extraction on target
                with torch.no_grad():
                    rectified_flow_target = noise.float() - batch.latents.float()
                    target_feature_list = self.dfe(torch.cat([rectified_flow_target, noise.float()], dim=1))
                
                # do diffusion feature extraction on prediction
                pred_feature_list = self.dfe(torch.cat([noise_pred.float(), noise.float()], dim=1))
                
                dfe_loss = 0.0
                for i in range(len(target_feature_list)):
                    dfe_loss += torch.nn.functional.mse_loss(pred_feature_list[i], target_feature_list[i], reduction="mean")
                
                additional_loss += dfe_loss * self.train_config.diffusion_feature_extractor_weight * 100.0
            elif self.dfe.version in [3, 4, 5, 6, 7, 8, 9, 10]:
                dfe_loss = self.dfe(
                    noise=noise,
                    noise_pred=noise_pred,
                    noisy_latents=noisy_latents,
                    timesteps=timesteps,
                    batch=batch,
                    scheduler=self.sd.noise_scheduler
                )
                dfe_loss = dfe_loss.mean()
                self.additional_logs['loss/dfe'] = dfe_loss.item()
                additional_loss += dfe_loss * self.train_config.diffusion_feature_extractor_weight 
            else:
                raise ValueError(f"Unknown diffusion feature extractor version {self.dfe.version}")
        
        if self.train_config.do_guidance_loss:
            with torch.no_grad():
                # we make cached blank prompt embeds that match the batch size
                unconditional_embeds = concat_prompt_embeds(
                    [self.unconditional_embeds] * noisy_latents.shape[0],
                )
                unconditional_target = self.predict_noise(
                    noisy_latents=noisy_latents,
                    timesteps=timesteps,
                    conditional_embeds=unconditional_embeds,
                    unconditional_embeds=None,
                    batch=batch,
                )
                # joint audio models: this pass's DTO carries its own audio pred
                audio_uncond = unconditional_target.get('audio') if isinstance(unconditional_target, DTO) else None
                is_video = len(target.shape) == 5
                
                if self.train_config.do_guidance_loss_cfg_zero:
                    # zero cfg
                    # ref https://github.com/WeichenFan/CFG-Zero-star/blob/cdac25559e3f16cb95f0016c04c709ea1ab9452b/wan_pipeline.py#L557
                    batch_size = target.shape[0]
                    positive_flat = target.view(batch_size, -1)
                    negative_flat = unconditional_target.view(batch_size, -1)
                    # Calculate dot production
                    dot_product = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
                    # Squared norm of uncondition
                    squared_norm = torch.sum(negative_flat ** 2, dim=1, keepdim=True) + 1e-8
                    # st_star = v_cond^T * v_uncond / ||v_uncond||^2
                    st_star = dot_product / squared_norm

                    alpha = st_star
                    
                    alpha = alpha.view(batch_size, 1, 1, 1) if not is_video else alpha.view(batch_size, 1, 1, 1, 1)
                else:
                    alpha = 1.0

                guidance_scale = self._guidance_loss_target_batch
                if isinstance(guidance_scale, list):
                    guidance_scale = torch.tensor(guidance_scale).to(target.device, dtype=target.dtype)
                    guidance_scale = guidance_scale.view(-1, 1, 1, 1) if not is_video else guidance_scale.view(-1, 1, 1, 1, 1)

                if self.train_config.guidance_loss_schedule == 'sigma':
                    # the (target - uncond) sample direction carries s * fresh_noise
                    # that nothing can predict at low sigma, so decay the
                    # extrapolation toward a plain flow target as sigma falls
                    sigma = (timesteps.to(target.device) / 1000.0).to(target.dtype)
                    sigma = sigma.view(-1, 1, 1, 1) if not is_video else sigma.view(-1, 1, 1, 1, 1)
                    guidance_scale = 1.0 + (guidance_scale - 1.0) * sigma

                unconditional_target = unconditional_target * alpha
                target = unconditional_target + guidance_scale * (target - unconditional_target)

                # joint audio models carry their audio pred/target on the pred
                # DTOs. Extrapolate the audio target the same way so the audio
                # stream trains contrastively as well.
                if audio_target is not None and audio_uncond is not None:
                    a_dtype = audio_target.dtype
                    a_target = audio_target.float()
                    audio_uncond = audio_uncond.float()
                    audio_dims = [1] * (a_target.dim() - 1)
                    if self.train_config.do_guidance_loss_cfg_zero:
                        batch_size = a_target.shape[0]
                        a_pos_flat = a_target.view(batch_size, -1)
                        a_neg_flat = audio_uncond.view(batch_size, -1)
                        a_dot = torch.sum(a_pos_flat * a_neg_flat, dim=1, keepdim=True)
                        a_squared_norm = torch.sum(a_neg_flat ** 2, dim=1, keepdim=True) + 1e-8
                        audio_uncond = audio_uncond * (a_dot / a_squared_norm).view(-1, *audio_dims)

                    audio_guidance_scale = self._guidance_loss_target_batch
                    if isinstance(audio_guidance_scale, list):
                        audio_guidance_scale = torch.tensor(audio_guidance_scale).to(
                            a_target.device, dtype=a_target.dtype
                        ).view(-1, *audio_dims)

                    if self.train_config.guidance_loss_schedule == 'sigma':
                        # audio streams can run on their own remapped sigma
                        a_sigma = audio_sigma
                        if a_sigma is None:
                            a_sigma = timesteps / 1000.0
                        a_sigma = a_sigma.to(
                            a_target.device, dtype=a_target.dtype
                        ).view(-1, *audio_dims)
                        audio_guidance_scale = 1.0 + (audio_guidance_scale - 1.0) * a_sigma

                    audio_target = (
                        audio_uncond + audio_guidance_scale * (a_target - audio_uncond)
                    ).to(a_dtype).detach()

            if self.train_config.do_differential_guidance:
                with torch.no_grad():
                    guidance_scale = self.train_config.differential_guidance_scale
                    target = noise_pred + guidance_scale * (target - noise_pred)
            
        if target is None:
            target = noise

        pred = noise_pred

        if self.train_config.train_turbo:
            pred, target = self.process_output_for_turbo(pred, noisy_latents, timesteps, noise, batch)

        ignore_snr = False

        if loss_target == 'source' or loss_target == 'unaugmented':
            assert not self.train_config.train_turbo
            # ignore_snr = True
            if batch.sigmas is None:
                raise ValueError("Batch sigmas is None. This should not happen")

            # src https://github.com/huggingface/diffusers/blob/324d18fba23f6c9d7475b0ff7c777685f7128d40/examples/t2i_adapter/train_t2i_adapter_sdxl.py#L1190
            denoised_latents = noise_pred * (-batch.sigmas) + noisy_latents
            weighing = batch.sigmas ** -2.0
            if loss_target == 'source':
                # denoise the latent and compare to the latent in the batch
                target = batch.latents
            elif loss_target == 'unaugmented':
                # we have to encode images into latents for now
                # we also denoise as the unaugmented tensor is not a noisy diffirental
                with torch.no_grad():
                    unaugmented_latents = self.sd.encode_images(batch.unaugmented_tensor).to(self.device_torch, dtype=dtype)
                    target = unaugmented_latents.detach()

                # Get the target for loss depending on the prediction type
                if self.sd.noise_scheduler.config.prediction_type == "epsilon":
                    target = target  # we are computing loss against denoise latents
                elif self.sd.noise_scheduler.config.prediction_type == "v_prediction":
                    target = self.sd.noise_scheduler.get_velocity(target, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type {self.sd.noise_scheduler.config.prediction_type}")

            # mse loss without reduction
            loss_per_element = (weighing.float() * (denoised_latents.float() - target.float()) ** 2)
            loss = loss_per_element
        else:
            local_loss_scale = 1.0
            if self.train_config.t0_loss_target or self.train_config.do_fft_loss:
                # do the loss on a stepped timestep 0 prediction
                # doto handle doing priors, preservations, masking, etc
                with torch.no_grad():
                    tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
                    # expand shape to match noise_pred
                    while len(tv.shape) < len(noise_pred.shape):
                        tv = tv.unsqueeze(-1)
                        # min 0.001
                        tv = torch.clamp(tv, min=0.001)
                
                # step latent, use here or with do_fft_loss
                t0 = self.sd.get_x0_prediction(noise_pred, noisy_latents, tv)
                
                if self.train_config.t0_loss_target:
                    # replace the loss targets and pred
                    target = batch.latents.detach()
                    pred = t0
                    # handle velocity equiv loss if set. This scales t0 loss to match velocity of flowmatchhing loss
                    if self.train_config.t0_velocity_equiv_weight:
                        velocity_equiv_weight = (1.0 / torch.clamp(tv, min=0.01) ** 2)
                        local_loss_scale = velocity_equiv_weight
                        
                if self.train_config.do_fft_loss:
                    with torch.no_grad():
                        target_mag = torch.fft.rfft2(batch.latents.to(t0.device).float(), norm="ortho").abs()
                    pred_mag = torch.fft.rfft2(t0.float(), norm="ortho").abs()
                    fft_loss = F.mse_loss(pred_mag, target_mag, reduction="none")
                    if self.train_config.do_fft_velocity_equiv_weight:
                        velocity_equiv_weight = (1.0 / torch.clamp(tv, min=0.01) ** 2)
                        fft_loss = fft_loss * velocity_equiv_weight
                    fft_loss = fft_loss.mean()
                    self.additional_logs['loss/fft'] = fft_loss.item()
                    additional_loss += fft_loss
            # Per-sample loss. A batch normally holds one dataset: batches are
            # built inside each dataset when buckets are on, and reg / non-reg
            # use separate loaders. Pooled datasets and buckets-off runs mix
            # them, so the dataset-level loss choice is resolved per sample
            # instead of per batch (which is why it no longer needs batch_size 1).
            loss_specs = self.resolve_loss_specs(batch, pred.shape[0])
            if len(set(loss_specs)) == 1:
                # one metric for the whole batch: the plain path, unchanged
                loss_type, highpass_bands = loss_specs[0]
                loss = self.compute_diffusion_loss(
                    loss_type, pred, target, timesteps, batch, noise, noisy_latents
                )
                if highpass_bands > 0:
                    loss = highpass_residual_loss(pred, target, highpass_bands)
                    self.additional_logs['loss/highpass_bands'] = highpass_bands
            else:
                loss = self.compute_mixed_diffusion_loss(loss_specs, pred, target, timesteps)

            loss = loss * local_loss_scale
            
            # apply model specific loss scaling
            loss = self.sd.scale_loss(loss)
                
            do_weighted_timesteps = False
            if self.sd.is_flow_matching:
                if self.train_config.linear_timesteps or self.train_config.linear_timesteps2:
                    do_weighted_timesteps = True
                if self.train_config.timestep_type == "weighted":
                    # use the noise scheduler to get the weights for the timesteps
                    do_weighted_timesteps = True

            # handle linear timesteps and only adjust the weight of the timesteps
            if do_weighted_timesteps:
                # calculate the weights for the timesteps
                timestep_weight = self.sd.noise_scheduler.get_weights_for_timesteps(
                    timesteps,
                    v2=self.train_config.linear_timesteps2,
                    timestep_type=self.train_config.timestep_type,
                    x0_pred=self.sd.x0_pred,
                ).to(loss.device, dtype=loss.dtype)
                if len(loss.shape) == 4:
                    timestep_weight = timestep_weight.view(-1, 1, 1, 1).detach()
                elif len(loss.shape) == 5:
                    timestep_weight = timestep_weight.view(-1, 1, 1, 1, 1).detach()
                loss = loss * timestep_weight

        if dopsd_normal_target is not None:
            if self.train_config.loss_type == "mae":
                bleed_loss = torch.nn.functional.l1_loss(pred.float(), dopsd_normal_target.float(), reduction="none")
            else:
                bleed_loss = torch.nn.functional.mse_loss(pred.float(), dopsd_normal_target.float(), reduction="none")
            # scale normal loss to the dopsd loss magnitude, then apply bleed strength
            with torch.no_grad():
                bleed_scale = loss.detach().mean() / bleed_loss.detach().mean().clamp(min=1e-8)
            bleed_strength = float(getattr(self.sd, 'dopsd_bleed_strength', 1.0))
            loss = loss + bleed_loss * bleed_scale * bleed_strength

        if self.train_config.do_prior_divergence and prior_pred is not None:
            loss = loss + (torch.nn.functional.mse_loss(pred.float(), prior_pred.float(), reduction="none") * -1.0)

        if self.train_config.train_turbo:
            mask_multiplier = mask_multiplier[:, 3:, :, :]
            # resize to the size of the loss
            mask_multiplier = torch.nn.functional.interpolate(mask_multiplier, size=(pred.shape[2], pred.shape[3]), mode='nearest')

        if len(noise_pred.shape) == 4 and torch.is_tensor(mask_multiplier):
            mask_multiplier = self._apply_face_suppression(
                mask_multiplier,
                batch,
                latent_h=pred.shape[2],
                latent_w=pred.shape[3],
            )

        # multiply by our mask
        try:
            if len(noise_pred.shape) == 5:
                # video B,C,T,H,W
                mask_multiplier = mask_multiplier.unsqueeze(2)  # add time dimension back for video
                mask_multiplier = mask_multiplier.repeat(1, 1, noise_pred.shape[2], 1, 1)
            loss = loss * mask_multiplier
        except Exception as e:
            # todo handle mask with video models
            print("Could not apply mask multiplier to loss")
            print(e)
            pass

        prior_loss = None
        if self.train_config.inverted_mask_prior and prior_pred is not None and prior_mask_multiplier is not None:
            assert not self.train_config.train_turbo
            if self.train_config.loss_type == "mae":
                prior_loss = torch.nn.functional.l1_loss(pred.float(), prior_pred.float(), reduction="none")
            else:
                prior_loss = torch.nn.functional.mse_loss(pred.float(), prior_pred.float(), reduction="none")

            prior_loss = prior_loss * prior_mask_multiplier * self.train_config.inverted_mask_prior_multiplier
            if not torch.isfinite(prior_loss).all():
                print_acc("Prior loss is nan")
                prior_loss = None
            else:
                if len(noise_pred.shape) == 5:
                    # video B,C,T,H,W
                    prior_loss = prior_loss.mean([1, 2, 3, 4])
                else:
                    prior_loss = prior_loss.mean([1, 2, 3])
                # loss = loss + prior_loss
                # loss = loss + prior_loss
            # loss = loss + prior_loss
        if len(noise_pred.shape) == 5:
            loss = loss.mean([1, 2, 3, 4])
        else:
            loss = loss.mean([1, 2, 3])
        # apply loss multiplier before prior loss
        # multiply by our mask
        try:
            loss = loss * loss_multiplier
        except:
            # todo handle mask with video models
            pass
        if prior_loss is not None:
            loss = loss + prior_loss

        if not self.train_config.train_turbo:
            if self.train_config.learnable_snr_gos:
                # add snr_gamma
                loss = apply_learnable_snr_gos(loss, timesteps, self.snr_gos)
            elif self.train_config.snr_gamma is not None and self.train_config.snr_gamma > 0.000001 and not ignore_snr:
                # add snr_gamma
                loss = apply_snr_weight(loss, timesteps, self.sd.noise_scheduler, self.train_config.snr_gamma,
                                        fixed=True)
            elif self.train_config.min_snr_gamma is not None and self.train_config.min_snr_gamma > 0.000001 and not ignore_snr:
                # add min_snr_gamma
                loss = apply_snr_weight(loss, timesteps, self.sd.noise_scheduler, self.train_config.min_snr_gamma)

        # Hand the per-sample vector to the per-dataset log before it is reduced.
        # The scalar below is all the caller has, and it says nothing about the
        # individual datasets once a batch can mix metrics.
        if loss_specs is not None:
            self._step_per_sample_loss = loss.detach()
            self._step_loss_specs = loss_specs

        loss = loss.mean()

        # check for audio loss
        if audio_pred is not None and audio_target is not None:
            audio_loss = torch.nn.functional.mse_loss(audio_pred.float(), audio_target.float(), reduction="mean")
            audio_loss = audio_loss * self.train_config.audio_loss_multiplier
            self.additional_logs['loss/img'] = loss.item()
            self.additional_logs['loss/audio'] = audio_loss.item()
            loss = loss + audio_loss

        # check for additional losses
        if self.adapter is not None and hasattr(self.adapter, "additional_loss") and self.adapter.additional_loss is not None:

            loss = loss + self.adapter.additional_loss.mean()
            self.adapter.additional_loss = None

        if self.train_config.target_norm_std:
            # seperate out the batch and channels
            pred_std = noise_pred.std([2, 3], keepdim=True)
            norm_std_loss = torch.abs(self.train_config.target_norm_std_value - pred_std).mean()
            loss = loss + norm_std_loss


        loss = loss + additional_loss

        depth_aux_loss = self._compute_depth_aux_loss(
            noise_pred,
            noisy_latents,
            timesteps,
            batch,
            loss_split_diff_depth=loss_split_diff_depth,
            step_is_diffusion=step_is_diffusion,
        )
        loss = loss + depth_aux_loss
        identity_aux_loss = self._compute_identity_aux_loss(noise_pred, noisy_latents, timesteps, batch)
        loss = loss + identity_aux_loss
        vae_anchor_aux_loss = self._compute_vae_anchor_aux_loss(noise_pred, noisy_latents, timesteps, batch)
        loss = loss + vae_anchor_aux_loss
        latent_perceptual_aux_loss = self._compute_latent_perceptual_loss(noise_pred, noisy_latents, timesteps, batch)
        loss = loss + latent_perceptual_aux_loss
        augmentation_restoration_aux_loss = self._compute_augmentation_restoration_loss(
            noise_pred, noisy_latents, timesteps, batch
        )
        loss = loss + augmentation_restoration_aux_loss
        body_proportion_aux_loss = self._compute_body_proportion_aux_loss(noise_pred, noisy_latents, timesteps, batch)
        loss = loss + body_proportion_aux_loss
        landmark_aux_loss = self._compute_landmark_aux_loss(noise_pred, noisy_latents, timesteps, batch)
        loss = loss + landmark_aux_loss
        body_shape_aux_loss = self._compute_body_shape_aux_loss(noise_pred, noisy_latents, timesteps, batch)
        loss = loss + body_shape_aux_loss
        normal_aux_loss = self._compute_normal_aux_loss(noise_pred, noisy_latents, timesteps, batch)
        loss = loss + normal_aux_loss
        
        if hasattr(self.sd, "get_additional_loss"):
            additional_model_loss = self.sd.get_additional_loss(pred, target)
            if additional_model_loss is not None:
                loss = loss + additional_model_loss
                self.additional_logs["additional_model_loss"] = additional_model_loss.item()
            # per-term breakdown, if the model keeps one
            self.additional_logs.update(getattr(self.sd, "additional_loss_logs", None) or {})

        if self.train_config.max_loss_debug and self.train_config.max_loss is not None:
            if loss.item() > self.train_config.max_loss:
                print_acc(f"Loss {loss.item()} is greater than max loss {self.train_config.max_loss}. Clipping to max loss.")
                print_acc(f"timesteps: {timesteps}")

        if self.train_config.max_loss is not None:
            loss = torch.clamp(loss, max=self.train_config.max_loss)
        
        return loss

    def preprocess_batch(self, batch: 'DataLoaderBatchDTO'):
        return batch

    def get_guided_loss(
            self,
            noisy_latents: torch.Tensor,
            conditional_embeds: PromptEmbeds,
            match_adapter_assist: bool,
            network_weight_list: list,
            timesteps: torch.Tensor,
            pred_kwargs: dict,
            batch: 'DataLoaderBatchDTO',
            noise: torch.Tensor,
            unconditional_embeds: Optional[PromptEmbeds] = None,
            **kwargs
    ):
        loss = get_guidance_loss(
            noisy_latents=noisy_latents,
            conditional_embeds=conditional_embeds,
            match_adapter_assist=match_adapter_assist,
            network_weight_list=network_weight_list,
            timesteps=timesteps,
            pred_kwargs=pred_kwargs,
            batch=batch,
            noise=noise,
            sd=self.sd,
            unconditional_embeds=unconditional_embeds,
            train_config=self.train_config,
            **kwargs
        )

        return loss
    
    
    # ------------------------------------------------------------------
    #  Mean-Flow loss (Geng et al., “Mean Flows for One-step Generative
    #  Modelling”, 2025 – see Alg. 1 + Eq. (6) of the paper)
    # This version avoids jvp / double-back-prop issues with Flash-Attention
    # adapted from the work of lodestonerock
    # ------------------------------------------------------------------
    def get_mean_flow_loss(
            self,
            noisy_latents: torch.Tensor,
            conditional_embeds: PromptEmbeds,
            match_adapter_assist: bool,
            network_weight_list: list,
            timesteps: torch.Tensor,
            pred_kwargs: dict,
            batch: 'DataLoaderBatchDTO',
            noise: torch.Tensor,
            unconditional_embeds: Optional[PromptEmbeds] = None,
            **kwargs
    ):
        dtype = get_torch_dtype(self.train_config.dtype)
        total_steps = float(self.sd.noise_scheduler.config.num_train_timesteps)  # e.g. 1000
        base_eps = 1e-3
        min_time_gap = 1e-2
        
        with torch.no_grad():
            num_train_timesteps = self.sd.noise_scheduler.config.num_train_timesteps
            batch_size = batch.latents.shape[0]
            timestep_t_list = []
            timestep_r_list = []

            for i in range(batch_size):
                t1 = random.randint(0, num_train_timesteps - 1)
                t2 = random.randint(0, num_train_timesteps - 1)
                t_t = self.sd.noise_scheduler.timesteps[min(t1, t2)]
                t_r = self.sd.noise_scheduler.timesteps[max(t1, t2)]
                if (t_t - t_r).item() < min_time_gap * 1000:
                    scaled_time_gap = min_time_gap * 1000
                    if t_t.item() + scaled_time_gap > 1000:
                        t_r = t_r - scaled_time_gap
                    else:
                        t_t = t_t + scaled_time_gap
                timestep_t_list.append(t_t)
                timestep_r_list.append(t_r)

            timesteps_t = torch.stack(timestep_t_list, dim=0).float()
            timesteps_r = torch.stack(timestep_r_list, dim=0).float()

            t_frac = timesteps_t / total_steps  # [0,1]
            r_frac = timesteps_r / total_steps  # [0,1]

            latents_clean = batch.latents.to(dtype)
            noise_sample = noise.to(dtype)

            lerp_vector = latents_clean * (1.0 - t_frac[:, None, None, None]) + noise_sample * t_frac[:, None, None, None]

            eps = base_eps

            # concatenate timesteps as input for u(z, r, t)
            timesteps_cat = torch.cat([t_frac, r_frac], dim=0) * total_steps

        # model predicts u(z, r, t)
        u_pred = self.predict_noise(
            noisy_latents=lerp_vector.to(dtype),
            timesteps=timesteps_cat.to(dtype),
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            batch=batch,
            **pred_kwargs
        )

        with torch.no_grad():
            t_frac_plus_eps = (t_frac + eps).clamp(0.0, 1.0)
            lerp_perturbed = latents_clean * (1.0 - t_frac_plus_eps[:, None, None, None]) + noise_sample * t_frac_plus_eps[:, None, None, None]
            timesteps_cat_perturbed = torch.cat([t_frac_plus_eps, r_frac], dim=0) * total_steps

            u_perturbed = self.predict_noise(
                noisy_latents=lerp_perturbed.to(dtype),
                timesteps=timesteps_cat_perturbed.to(dtype),
                conditional_embeds=conditional_embeds,
                unconditional_embeds=unconditional_embeds,
                batch=batch,
                **pred_kwargs
            )

        # compute du/dt via finite difference (detached)
        du_dt = (u_perturbed - u_pred).detach() / eps
        # du_dt = (u_perturbed - u_pred).detach()
        du_dt = du_dt.to(dtype)
        
        
        time_gap = (t_frac - r_frac)[:, None, None, None].to(dtype)
        time_gap.clamp(min=1e-4)
        u_shifted = u_pred + time_gap * du_dt
        # u_shifted = u_pred + du_dt / time_gap
        # u_shifted = u_pred

        # a step is done like this:
        # stepped_latent = model_input + (timestep_next - timestep) * model_output
        
        # flow target velocity
        # v_target = (noise_sample - latents_clean) / time_gap
        # flux predicts opposite of velocity, so we need to invert it
        v_target = (latents_clean - noise_sample) / time_gap

        # compute loss
        loss = torch.nn.functional.mse_loss(
            u_shifted.float(),
            v_target.float(),
            reduction='none'
        )

        with torch.no_grad():
            pure_loss = loss.mean().detach()
            pure_loss.requires_grad_(True)

        loss = loss.mean()
        if loss.item() > 1e3:
            pass
        self.accelerator.backward(loss)
        return pure_loss



    def get_prior_prediction(
            self,
            noisy_latents: torch.Tensor,
            conditional_embeds: PromptEmbeds,
            match_adapter_assist: bool,
            network_weight_list: list,
            timesteps: torch.Tensor,
            pred_kwargs: dict,
            batch: 'DataLoaderBatchDTO',
            noise: torch.Tensor,
            unconditional_embeds: Optional[PromptEmbeds] = None,
            conditioned_prompts=None,
            **kwargs
    ):
        # todo for embeddings, we need to run without trigger words
        was_unet_training = self.sd.unet.training
        was_network_active = False
        if self.network is not None:
            was_network_active = self.network.is_active
            self.network.is_active = False
        can_disable_adapter = False
        was_adapter_active = False
        if self.adapter is not None and (isinstance(self.adapter, IPAdapter) or
                                         isinstance(self.adapter, ReferenceAdapter) or
                                         (isinstance(self.adapter, CustomAdapter))
        ):
            can_disable_adapter = True
            was_adapter_active = self.adapter.is_active
            self.adapter.is_active = False

        if self.train_config.unload_text_encoder and self.adapter is not None and not isinstance(self.adapter, CustomAdapter):
            raise ValueError("Prior predictions currently do not support unloading text encoder with adapter")
        # do a prediction here so we can match its output with network multiplier set to 0.0
        with torch.no_grad():
            dtype = get_torch_dtype(self.train_config.dtype)

            embeds_to_use = conditional_embeds.clone().detach()
            # handle clip vision adapter by removing triggers from prompt and replacing with the class name
            if (self.adapter is not None and isinstance(self.adapter, ClipVisionAdapter)) or self.embedding is not None:
                prompt_list = batch.get_caption_list()
                class_name = ''

                triggers = ['[trigger]', '[name]']
                remove_tokens = []

                if self.embed_config is not None:
                    triggers.append(self.embed_config.trigger)
                    for i in range(1, self.embed_config.tokens):
                        remove_tokens.append(f"{self.embed_config.trigger}_{i}")
                    if self.embed_config.trigger_class_name is not None:
                        class_name = self.embed_config.trigger_class_name

                if self.adapter is not None:
                    triggers.append(self.adapter_config.trigger)
                    for i in range(1, self.adapter_config.num_tokens):
                        remove_tokens.append(f"{self.adapter_config.trigger}_{i}")
                    if self.adapter_config.trigger_class_name is not None:
                        class_name = self.adapter_config.trigger_class_name

                for idx, prompt in enumerate(prompt_list):
                    for remove_token in remove_tokens:
                        prompt = prompt.replace(remove_token, '')
                    for trigger in triggers:
                        prompt = prompt.replace(trigger, class_name)
                    prompt_list[idx] = prompt

                if batch.prompt_embeds is not None:
                    embeds_to_use = batch.prompt_embeds.clone().to(self.device_torch, dtype=dtype)
                else:
                    prompt_kwargs = {}
                    if self.sd.encode_control_in_text_embeddings and batch.control_tensor is not None:
                        prompt_kwargs['control_images'] = batch.control_tensor.to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        prompt_kwargs['target_size'] = self.get_batch_target_size(batch)
                    embeds_to_use = self.sd.encode_prompt(
                        prompt_list,
                        long_prompts=self.do_long_prompts,
                        **prompt_kwargs).to(
                        self.device_torch,
                        dtype=dtype
                    ).detach()

            # dont use network on this
            # self.network.multiplier = 0.0
            self.sd.unet.eval()

            if self.adapter is not None and isinstance(self.adapter, IPAdapter) and not self.sd.is_flux and not self.sd.is_lumina2:
                # we need to remove the image embeds from the prompt except for flux
                embeds_to_use: PromptEmbeds = embeds_to_use.clone().detach()
                end_pos = embeds_to_use.text_embeds.shape[1] - self.adapter_config.num_tokens
                embeds_to_use.text_embeds = embeds_to_use.text_embeds[:, :end_pos, :]
                if unconditional_embeds is not None:
                    unconditional_embeds = unconditional_embeds.clone().detach()
                    unconditional_embeds.text_embeds = unconditional_embeds.text_embeds[:, :end_pos]

            if unconditional_embeds is not None:
                unconditional_embeds = unconditional_embeds.to(self.device_torch, dtype=dtype).detach()
            
            guidance_embedding_scale = self.train_config.cfg_scale
            if self.train_config.do_guidance_loss:
                guidance_embedding_scale = self._guidance_loss_target_batch

            prior_pred = self.sd.predict_noise(
                latents=noisy_latents.to(self.device_torch, dtype=dtype).detach(),
                conditional_embeddings=embeds_to_use.to(self.device_torch, dtype=dtype).detach(),
                unconditional_embeddings=unconditional_embeds,
                timestep=timesteps,
                guidance_scale=self.train_config.cfg_scale,
                guidance_embedding_scale=guidance_embedding_scale,
                rescale_cfg=self.train_config.cfg_rescale,
                batch=batch,
                **pred_kwargs  # adapter residuals in here
            )
            if was_unet_training:
                self.sd.unet.train()
            prior_pred = prior_pred.detach()
            # remove the residuals as we wont use them on prediction when matching control
            if match_adapter_assist and 'down_intrablock_additional_residuals' in pred_kwargs:
                del pred_kwargs['down_intrablock_additional_residuals']
            if match_adapter_assist and 'down_block_additional_residuals' in pred_kwargs:
                del pred_kwargs['down_block_additional_residuals']
            if match_adapter_assist and 'mid_block_additional_residual' in pred_kwargs:
                del pred_kwargs['mid_block_additional_residual']

            if can_disable_adapter:
                self.adapter.is_active = was_adapter_active
            # restore network
            # self.network.multiplier = network_weight_list
            if self.network is not None:
                self.network.is_active = was_network_active
        return prior_pred

    @staticmethod
    def _sanitize_metric_token(value: str, max_len: int = 28) -> str:
        text = str(value).strip()
        if text == "":
            return "unknown"

        cleaned_chars = []
        for ch in text:
            if ch.isalnum() or ch in ["-", "_"]:
                cleaned_chars.append(ch)
            else:
                cleaned_chars.append("-")

        cleaned = "".join(cleaned_chars)
        while "--" in cleaned:
            cleaned = cleaned.replace("--", "-")
        cleaned = cleaned.strip("-_")
        if cleaned == "":
            cleaned = "unknown"
        if len(cleaned) > max_len:
            cleaned = cleaned[:max_len].rstrip("-_")
        return cleaned or "unknown"

    def _dataset_series_key(self, dataset_config) -> str:
        dataset_root = self._dataset_root(dataset_config)
        if dataset_root is not None:
            normalized_root = os.path.normcase(os.path.normpath(dataset_root))
            return f"root:{normalized_root}"

        dataset_name = dataset_config.name
        if dataset_name is not None and str(dataset_name).strip() != "":
            return f"name:{self._sanitize_metric_token(dataset_name, max_len=48)}"

        seq = getattr(dataset_config, "_aitk_dataset_seq", None)
        if isinstance(seq, int) and seq > 0:
            return f"seq:{seq}"

        return f"id:{id(dataset_config)}"

    def _dataset_series_key_for_config(self, dataset_config) -> str:
        series_key = getattr(dataset_config, "_aitk_dataset_series_key", None)
        if isinstance(series_key, str) and series_key != "":
            return series_key

        series_key = self._dataset_series_key_by_id.get(id(dataset_config))
        if series_key is not None:
            return series_key

        return self._dataset_series_key(dataset_config)

    def _dataset_sequence(self, dataset_config) -> int:
        series_key = self._dataset_series_key_for_config(dataset_config)
        mapped_seq = self._dataset_sequence_by_series_key.get(series_key)
        if isinstance(mapped_seq, int) and mapped_seq > 0:
            return mapped_seq

        seq = getattr(dataset_config, "_aitk_dataset_seq", None)
        if isinstance(seq, int) and seq > 0:
            return seq
        return self._dataset_sequence_by_id.get(id(dataset_config), 0)

    def _dataset_label(self, dataset_config) -> str:
        dataset_name = dataset_config.name
        if dataset_name is None:
            folder_path = dataset_config.folder_path
            if folder_path is None:
                folder_path = dataset_config.dataset_path
            if folder_path is None:
                folder_path = "unknown"
            dataset_name = os.path.basename(str(folder_path).rstrip("/"))
            if dataset_name == "":
                dataset_name = "unknown"
        return self._sanitize_metric_token(dataset_name, max_len=20)

    @staticmethod
    def _dataset_root(dataset_config) -> Optional[str]:
        root = dataset_config.dataset_path or dataset_config.folder_path
        if root is None:
            return None
        root = str(root)
        if os.path.isfile(root):
            root = os.path.dirname(root)
        return os.path.abspath(root)

    def _dataset_metric_prefix(self, dataset_config) -> str:
        seq = self._dataset_sequence(dataset_config)
        series_key = self._dataset_series_key_for_config(dataset_config)
        dataset_label = self._dataset_label_by_series_key.get(series_key)
        if dataset_label is None:
            dataset_label = self._dataset_label(dataset_config)
        return f"d{seq}/{dataset_label}"

    def _dataset_subdir_label(self, file_item: FileItemDTO) -> str:
        file_dir = os.path.dirname(str(file_item.path))
        if file_dir == "":
            return "root"

        dataset_root = self._dataset_root(file_item.dataset_config)
        if dataset_root is not None:
            file_dir_abs = os.path.abspath(file_dir)
            try:
                if os.path.commonpath([dataset_root, file_dir_abs]) == dataset_root:
                    rel = os.path.relpath(file_dir_abs, dataset_root)
                    if rel in [".", ""]:
                        return "root"
                    return self._sanitize_metric_token(os.path.basename(rel), max_len=24)
            except ValueError:
                pass

        return self._sanitize_metric_token(os.path.basename(file_dir), max_len=24)

    def _dataset_metric_key(self, file_item: FileItemDTO, include_subdir: bool) -> str:
        prefix = self._dataset_metric_prefix(file_item.dataset_config)
        if not include_subdir:
            return prefix
        return f"{prefix}/{self._dataset_subdir_label(file_item)}"

    def _log_loss_by_dataset(
        self,
        batch: DataLoaderBatchDTO,
        effective_loss: torch.Tensor,
        raw_loss: Optional[torch.Tensor] = None,
    ):
        """Log the loss each dataset actually contributed.

        ``calculate_loss`` reduces the batch to a scalar, so the caller only has
        that number. Reporting it once per dataset made every dataset in a batch
        show the same value, which was already misleading when a dataset set
        loss_multiplier and is wrong outright now that a batch can mix metrics.
        When the per-sample vector from this step is available, group it by
        dataset instead; otherwise fall back to the scalar as before.
        """
        if not self.train_config.log_loss_by_dataset:
            return

        per_sample = getattr(self, '_step_per_sample_loss', None)
        file_items = list(getattr(batch, 'file_items', None) or [])
        use_per_sample = (
            per_sample is not None
            and per_sample.dim() >= 1
            and per_sample.shape[0] == len(file_items)
            and len(file_items) > 0
        )

        multipliers = None
        if use_per_sample:
            raw_multipliers = getattr(batch, 'loss_multiplier_list', None)
            if raw_multipliers is not None and len(raw_multipliers) == len(file_items):
                multipliers = torch.tensor(
                    raw_multipliers, device=per_sample.device, dtype=per_sample.dtype
                )

        has_raw_loss = (
            self.train_config.log_loss_by_dataset_raw
            and raw_loss is not None
            and torch.isfinite(raw_loss).all().item()
        )

        logged_dataset_keys = set()
        for file_item in file_items or batch.file_items:
            dataset_key = self._dataset_metric_key(file_item, include_subdir=True)
            if dataset_key in logged_dataset_keys:
                continue
            logged_dataset_keys.add(dataset_key)

            if use_per_sample:
                indices = [
                    index
                    for index, item in enumerate(file_items)
                    if self._dataset_metric_key(item, include_subdir=True) == dataset_key
                ]
                group = per_sample[indices]
                if not torch.isfinite(group).all().item():
                    continue
                effective_value = group.mean().item()
                if multipliers is not None:
                    # the trainer scales the batch scalar by the mean multiplier;
                    # report this group with its own, which is what the dataset
                    # actually contributes
                    effective_value *= multipliers[indices].mean().item()
                self.additional_logs[f"loss_by_dataset/{dataset_key}/effective"] = effective_value
                if has_raw_loss:
                    self.additional_logs[f"loss_by_dataset/{dataset_key}/raw"] = group.mean().item()
                continue

            # fallback: the batch scalar, as before
            if not torch.isfinite(effective_loss).all().item():
                continue
            self.additional_logs[f"loss_by_dataset/{dataset_key}/effective"] = effective_loss.item()
            if has_raw_loss:
                self.additional_logs[f"loss_by_dataset/{dataset_key}/raw"] = raw_loss.item()

    def _resolve_reg_consistency_settings(self, file_item: FileItemDTO):
        dataset_config = file_item.dataset_config
        mode = dataset_config.reg_consistency_mode
        if mode is None:
            mode = self.train_config.reg_consistency_mode
        loss_type = dataset_config.reg_consistency_loss_type
        if loss_type is None:
            loss_type = self.train_config.reg_consistency_loss_type
        tolerance = dataset_config.reg_consistency_tolerance
        if tolerance is None:
            tolerance = self.train_config.reg_consistency_tolerance
        smooth_l1_beta = dataset_config.reg_consistency_smooth_l1_beta
        if smooth_l1_beta is None:
            smooth_l1_beta = self.train_config.reg_consistency_smooth_l1_beta
        dataset_reg_consistency_multiplier = dataset_config.reg_consistency_multiplier
        if dataset_reg_consistency_multiplier is None:
            dataset_reg_consistency_multiplier = 1.0
        effective_multiplier = (
            self.train_config.reg_consistency_multiplier
            * dataset_reg_consistency_multiplier
            * dataset_config.loss_multiplier
        )
        return mode, loss_type, tolerance, smooth_l1_beta, effective_multiplier

    def _apply_reg_consistency_loss(
        self,
        *,
        loss: torch.Tensor,
        noise_pred: torch.Tensor,
        prior_pred: torch.Tensor,
        batch: DataLoaderBatchDTO,
    ) -> torch.Tensor:
        reg_indices = [idx for idx, file_item in enumerate(batch.file_items) if file_item.is_reg]
        if len(reg_indices) == 0:
            return loss

        raw_loss_list = []
        effective_loss_list = []
        mode_set = set()
        dataset_effective_loss = {}

        for idx in reg_indices:
            file_item = batch.file_items[idx]
            mode, loss_type, tolerance, smooth_l1_beta, effective_multiplier = self._resolve_reg_consistency_settings(file_item)
            mode_set.add(mode)
            raw_loss = compute_reg_consistency_loss(
                noise_pred[idx:idx + 1],
                prior_pred[idx:idx + 1],
                loss_type=loss_type,
                tolerance=tolerance,
                smooth_l1_beta=smooth_l1_beta,
            )
            effective_loss = raw_loss * effective_multiplier

            raw_loss_list.append(raw_loss)
            effective_loss_list.append(effective_loss)

            dataset_key = self._dataset_metric_key(file_item, include_subdir=False)
            if dataset_key not in dataset_effective_loss:
                dataset_effective_loss[dataset_key] = []
            dataset_effective_loss[dataset_key].append(effective_loss)

        raw_loss = torch.stack(raw_loss_list).mean()
        effective_loss = torch.stack(effective_loss_list).mean()

        self.additional_logs["loss/reg_consistency/raw"] = raw_loss.item()
        self.additional_logs["loss/reg_consistency/effective"] = effective_loss.item()
        for dataset_key, dataset_losses in dataset_effective_loss.items():
            self.additional_logs[f"loss_by_dataset/{dataset_key}/reg_consistency_effective"] = torch.stack(dataset_losses).mean().item()

        mode = "add" if len(mode_set) > 1 else list(mode_set)[0]
        if mode == "replace":
            return effective_loss
        if mode == "add":
            return loss + effective_loss
        raise ValueError(f"Unknown reg consistency mode: {mode}")

    def _get_bad_state_pool(self) -> BadStatePool:
        if self.bad_state_pool is None:
            cfg = self.train_config.bad_state_guard
            self.bad_state_pool = BadStatePool(
                path=cfg.path,
                sd=self.sd,
                cache_latents=cfg.cache_latents,
                match_strategy=cfg.match_strategy,
                resize_mode=cfg.resize_mode,
            )
        return self.bad_state_pool

    def _maybe_apply_bad_state_guard_loss(
        self,
        *,
        loss: torch.Tensor,
        noisy_latents: torch.Tensor,
        conditional_embeds: PromptEmbeds,
        match_adapter_assist: bool,
        network_weight_list: list,
        timesteps: torch.Tensor,
        pred_kwargs: dict,
        batch: DataLoaderBatchDTO,
        noise: torch.Tensor,
        unconditional_embeds: Optional[PromptEmbeds],
        is_reg: bool,
    ) -> torch.Tensor:
        cfg = self.train_config.bad_state_guard
        if not cfg.enabled:
            return loss
        if not self.sd.is_flow_matching:
            raise ValueError("bad_state_guard currently requires a flow-matching model")
        if cfg.loss_type != "targeted_flow":
            raise ValueError(
                f"Unsupported bad_state_guard.loss_type: {cfg.loss_type}. "
                f"Current supported values: targeted_flow"
            )
        if is_reg and not cfg.apply_to_reg:
            return loss
        if random.random() >= cfg.probability:
            return loss

        bad_state_pool = self._get_bad_state_pool()
        bad_latents = bad_state_pool.get_latents_like(batch.latents, batch)
        original_unconditional_latents = batch.unconditional_latents
        batch.unconditional_latents = bad_latents
        try:
            guard_loss, guard_details = targeted_flow_guidance(
                noisy_latents=noisy_latents,
                conditional_embeds=conditional_embeds,
                match_adapter_assist=match_adapter_assist,
                network_weight_list=network_weight_list,
                timesteps=timesteps,
                pred_kwargs=pred_kwargs,
                batch=batch,
                noise=noise,
                sd=self.sd,
                unconditional_embeds=unconditional_embeds,
                train_config=self.train_config,
                bad_state_guard_cfg=cfg,
                current_step=self.step_num,
                return_details=True,
            )
        finally:
            batch.unconditional_latents = original_unconditional_latents

        effective_guard_loss = guard_loss * cfg.multiplier
        self.additional_logs["loss/bad_state_guard/base_raw"] = guard_details.get("base_loss", 0.0)
        self.additional_logs["loss/bad_state_guard/base_effective"] = guard_details.get("base_effective", 0.0) * cfg.multiplier
        self.additional_logs["bad_state_guard/repel_triggered"] = guard_details.get("repel_triggered", 0.0)
        self.additional_logs["bad_state_guard/repel_score"] = guard_details.get("repel_score", 0.0)
        self.additional_logs["loss/bad_state_guard/repel_raw"] = guard_details.get("repel_raw", 0.0)
        self.additional_logs["loss/bad_state_guard/repel_effective"] = guard_details.get("repel_effective", 0.0) * cfg.multiplier
        self.additional_logs["bad_state_guard/repel_scale"] = guard_details.get("repel_scale", 1.0)
        self.additional_logs["loss/bad_state_guard/raw"] = guard_loss.item()
        self.additional_logs["loss/bad_state_guard/effective"] = effective_guard_loss.item()
        self.additional_logs["bad_state_guard/applied"] = 1.0
        return loss + effective_guard_loss

    def before_unet_predict(self):
        pass

    def after_unet_predict(self):
        pass

    def end_of_training_loop(self):
        pass

    def predict_noise(
        self,
        noisy_latents: torch.Tensor,
        timesteps: Union[int, torch.Tensor] = 1,
        conditional_embeds: Union[PromptEmbeds, None] = None,
        unconditional_embeds: Union[PromptEmbeds, None] = None,
        batch: Optional['DataLoaderBatchDTO'] = None,
        is_primary_pred: bool = False,
        **kwargs,
    ):
        dtype = get_torch_dtype(self.train_config.dtype)
        guidance_embedding_scale = self.train_config.cfg_scale
        if self.train_config.do_guidance_loss:
            guidance_embedding_scale = self._guidance_loss_target_batch
        return self.sd.predict_noise(
            latents=noisy_latents.to(self.device_torch, dtype=dtype),
            conditional_embeddings=conditional_embeds.to(self.device_torch, dtype=dtype),
            unconditional_embeddings=unconditional_embeds,
            timestep=timesteps,
            guidance_scale=self.train_config.cfg_scale,
            guidance_embedding_scale=guidance_embedding_scale,
            detach_unconditional=False,
            rescale_cfg=self.train_config.cfg_rescale,
            bypass_guidance_embedding=self.train_config.bypass_guidance_embedding,
            batch=batch,
            **kwargs
        )
    

    def train_llm_accumulation(self, batch: DataLoaderBatchDTO, accum_scale: float = 1.0):
        """Text-generating models (BaseModel.is_llm): no noise, scheduler, VAE or prompt
        encoding. The model computes its own loss from the batch (cached media + captions)
        and reports per-term logs through additional_loss_logs."""
        network = self.network if self.network is not None else BlankNetwork()
        network.multiplier = batch.get_network_weight_list()
        with torch.no_grad():
            loss_multiplier = torch.tensor(batch.loss_multiplier_list).to(self.device_torch, dtype=torch.float32)
        with network:
            with self.timer('llm_loss'):
                loss = self.sd.get_llm_loss(batch)
            self.additional_logs.update(getattr(self.sd, "additional_loss_logs", None) or {})
            if not torch.isfinite(loss):
                print_acc("loss is nan")
                loss = torch.zeros_like(loss).requires_grad_(True)
            with self.timer('backward'):
                loss = loss * loss_multiplier.mean()
                # backward stays inside the network context (see the note in the diffusion path)
                self.accelerator.backward(loss * accum_scale if accum_scale != 1.0 else loss)
        return loss.detach()

    def train_single_accumulation(self, batch: DataLoaderBatchDTO, accum_scale: float = 1.0):
        # accum_scale: 1 / number of micro-batches accumulated per optimizer step, so the
        # summed gradients equal the mean over the effective batch. Applied to the backward
        # only; the returned loss stays unscaled for logging.
        if getattr(self.sd, 'is_llm', False):
            return self.train_llm_accumulation(batch, accum_scale=accum_scale)
        with torch.no_grad():
            self.timer.start('preprocess_batch')
            if isinstance(self.adapter, CustomAdapter):
                batch = self.adapter.edit_batch_raw(batch)
            batch = self.preprocess_batch(batch)
            if isinstance(self.adapter, CustomAdapter):
                batch = self.adapter.edit_batch_processed(batch)
            dtype = get_torch_dtype(self.train_config.dtype)
            # sanity check
            if self.sd.vae.dtype != self.sd.vae_torch_dtype:
                self.sd.vae = self.sd.vae.to(self.sd.vae_torch_dtype)
            if isinstance(self.sd.text_encoder, list):
                for encoder in self.sd.text_encoder:
                    if encoder.dtype != self.sd.te_torch_dtype:
                        encoder.to(self.sd.te_torch_dtype)
            else:
                if self.sd.text_encoder.dtype != self.sd.te_torch_dtype:
                    self.sd.text_encoder.to(self.sd.te_torch_dtype)

            noisy_latents, noise, timesteps, conditioned_prompts, imgs = self.process_general_training_batch(batch)
            if self.train_config.do_cfg or self.train_config.do_random_cfg:
                # pick random negative prompts
                if self.negative_prompt_pool is not None:
                    negative_prompts = []
                    for i in range(noisy_latents.shape[0]):
                        num_neg = random.randint(1, self.train_config.max_negative_prompts)
                        this_neg_prompts = [random.choice(self.negative_prompt_pool) for _ in range(num_neg)]
                        this_neg_prompt = ', '.join(this_neg_prompts)
                        negative_prompts.append(this_neg_prompt)
                    self.batch_negative_prompt = negative_prompts
                else:
                    self.batch_negative_prompt = ['' for _ in range(batch.latents.shape[0])]

            if self.adapter and isinstance(self.adapter, CustomAdapter):
                # condition the prompt
                # todo handle more than one adapter image
                conditioned_prompts = self.adapter.condition_prompt(conditioned_prompts)

            network_weight_list = batch.get_network_weight_list()
            if self.train_config.single_item_batching:
                network_weight_list = network_weight_list + network_weight_list

            has_adapter_img = batch.control_tensor is not None
            has_clip_image = batch.clip_image_tensor is not None
            has_clip_image_embeds = batch.clip_image_embeds is not None
            has_reg_items = any([batch.file_items[idx].is_reg for idx in range(len(batch.file_items))])
            # force it to be true if doing regs as we handle those differently
            if has_reg_items:
                has_clip_image = True
                if self._clip_image_embeds_unconditional is not None:
                    has_clip_image_embeds = True  # we are caching embeds, handle that differently
                    has_clip_image = False

            # do prior pred if prior regularization batch
            do_reg_prior = False
            if any([batch.file_items[idx].prior_reg for idx in range(len(batch.file_items))]):
                do_reg_prior = True
            do_reg_consistency = self.train_config.reg_consistency_loss and has_reg_items

            if self.adapter is not None and isinstance(self.adapter, IPAdapter) and not has_clip_image and has_adapter_img:
                raise ValueError(
                    "IPAdapter control image is now 'clip_image_path' instead of 'control_path'. Please update your dataset config ")

            match_adapter_assist = False

            # check if we are matching the adapter assistant
            if self.assistant_adapter:
                if self.train_config.match_adapter_chance == 1.0:
                    match_adapter_assist = True
                elif self.train_config.match_adapter_chance > 0.0:
                    match_adapter_assist = torch.rand(
                        (1,), device=self.device_torch, dtype=dtype
                    ) < self.train_config.match_adapter_chance

            self.timer.stop('preprocess_batch')

            is_reg = False
            loss_multiplier = torch.ones((noisy_latents.shape[0], 1, 1, 1), device=self.device_torch, dtype=dtype)
            for idx, file_item in enumerate(batch.file_items):
                if file_item.is_reg:
                    loss_multiplier[idx] = loss_multiplier[idx] * self.train_config.reg_weight
                    is_reg = True

            adapter_images = None
            sigmas = None
            if has_adapter_img and (self.adapter or self.assistant_adapter):
                with self.timer('get_adapter_images'):
                    # todo move this to data loader
                    if batch.control_tensor is not None:
                        adapter_images = batch.control_tensor.to(self.device_torch, dtype=dtype).detach()
                        # match in channels
                        if self.assistant_adapter is not None:
                            in_channels = self.assistant_adapter.config.in_channels
                            if adapter_images.shape[1] != in_channels:
                                # we need to match the channels
                                adapter_images = adapter_images[:, :in_channels, :, :]
                    else:
                        raise NotImplementedError("Adapter images now must be loaded with dataloader")

            clip_images = None
            if has_clip_image:
                with self.timer('get_clip_images'):
                    # todo move this to data loader
                    if batch.clip_image_tensor is not None:
                        clip_images = batch.clip_image_tensor.to(self.device_torch, dtype=dtype).detach()

            mask_multiplier = torch.ones((noisy_latents.shape[0], 1, 1, 1), device=self.device_torch, dtype=dtype)
            if batch.mask_tensor is not None and self.sd.do_masked_loss:
                with self.timer('get_mask_multiplier'):
                    # upsampling no supported for bfloat16
                    mask_multiplier = batch.mask_tensor.to(self.device_torch, dtype=torch.float16).detach()
                    # scale down to the size of the latents, mask multiplier shape(bs, 1, width, height), noisy_latents shape(bs, channels, width, height)
                    if len(noisy_latents.shape) == 5:
                        # video B,C,T,H,W
                        h = noisy_latents.shape[3]
                        w = noisy_latents.shape[4]
                    else:
                        h = noisy_latents.shape[2]
                        w = noisy_latents.shape[3]
                    mask_multiplier = torch.nn.functional.interpolate(
                        mask_multiplier, size=(h, w)
                    )
                    # expand to match latents
                    mask_multiplier = mask_multiplier.expand(-1, noisy_latents.shape[1], -1, -1)
                    mask_multiplier = mask_multiplier.to(self.device_torch, dtype=dtype).detach()
                    # make avg 1.0
                    mask_multiplier = mask_multiplier / mask_multiplier.mean()

        def get_adapter_multiplier():
            if self.adapter and isinstance(self.adapter, T2IAdapter):
                # training a t2i adapter, not using as assistant.
                return 1.0
            elif match_adapter_assist:
                # training a texture. We want it high
                adapter_strength_min = 0.9
                adapter_strength_max = 1.0
            else:
                # training with assistance, we want it low
                # adapter_strength_min = 0.4
                # adapter_strength_max = 0.7
                adapter_strength_min = 0.5
                adapter_strength_max = 1.1

            adapter_conditioning_scale = torch.rand(
                (1,), device=self.device_torch, dtype=dtype
            )

            adapter_conditioning_scale = value_map(
                adapter_conditioning_scale,
                0.0,
                1.0,
                adapter_strength_min,
                adapter_strength_max
            )
            return adapter_conditioning_scale

        # flush()
        with self.timer('grad_setup'):

            # text encoding
            grad_on_text_encoder = False
            if self.train_config.train_text_encoder:
                grad_on_text_encoder = True

            if self.embedding is not None:
                grad_on_text_encoder = True

            if self.adapter and isinstance(self.adapter, ClipVisionAdapter):
                grad_on_text_encoder = True

            if self.adapter_config and self.adapter_config.type == 'te_augmenter':
                grad_on_text_encoder = True

            # have a blank network so we can wrap it in a context and set multipliers without checking every time
            if self.network is not None:
                network = self.network
            else:
                network = BlankNetwork()

            # set the weights
            network.multiplier = network_weight_list

        # activate network if it exits

        prompts_1 = conditioned_prompts
        prompts_2 = None
        if self.train_config.short_and_long_captions_encoder_split and self.sd.is_xl:
            prompts_1 = batch.get_caption_short_list()
            prompts_2 = conditioned_prompts

            # make the batch splits
        if self.train_config.single_item_batching:
            if self.model_config.refiner_name_or_path is not None:
                raise ValueError("Single item batching is not supported when training the refiner")
            batch_size = noisy_latents.shape[0]
            # chunk/split everything
            noisy_latents_list = torch.chunk(noisy_latents, batch_size, dim=0)
            noise_list = torch.chunk(noise, batch_size, dim=0)
            timesteps_list = torch.chunk(timesteps, batch_size, dim=0)
            conditioned_prompts_list = [[prompt] for prompt in prompts_1]
            if imgs is not None:
                imgs_list = torch.chunk(imgs, batch_size, dim=0)
            else:
                imgs_list = [None for _ in range(batch_size)]
            if adapter_images is not None:
                adapter_images_list = torch.chunk(adapter_images, batch_size, dim=0)
            else:
                adapter_images_list = [None for _ in range(batch_size)]
            if clip_images is not None:
                clip_images_list = torch.chunk(clip_images, batch_size, dim=0)
            else:
                clip_images_list = [None for _ in range(batch_size)]
            mask_multiplier_list = torch.chunk(mask_multiplier, batch_size, dim=0)
            if prompts_2 is None:
                prompt_2_list = [None for _ in range(batch_size)]
            else:
                prompt_2_list = [[prompt] for prompt in prompts_2]

        else:
            noisy_latents_list = [noisy_latents]
            noise_list = [noise]
            timesteps_list = [timesteps]
            conditioned_prompts_list = [prompts_1]
            imgs_list = [imgs]
            adapter_images_list = [adapter_images]
            clip_images_list = [clip_images]
            mask_multiplier_list = [mask_multiplier]
            if prompts_2 is None:
                prompt_2_list = [None]
            else:
                prompt_2_list = [prompts_2]

        for noisy_latents, noise, timesteps, conditioned_prompts, imgs, adapter_images, clip_images, mask_multiplier, prompt_2 in zip(
                noisy_latents_list,
                noise_list,
                timesteps_list,
                conditioned_prompts_list,
                imgs_list,
                adapter_images_list,
                clip_images_list,
                mask_multiplier_list,
                prompt_2_list
        ):

            # if self.train_config.negative_prompt is not None:
            #     # add negative prompt
            #     conditioned_prompts = conditioned_prompts + [self.train_config.negative_prompt for x in
            #                                                  range(len(conditioned_prompts))]
            #     if prompt_2 is not None:
            #         prompt_2 = prompt_2 + [self.train_config.negative_prompt for x in range(len(prompt_2))]

            with (network):
                # encode clip adapter here so embeds are active for tokenizer
                if self.adapter and isinstance(self.adapter, ClipVisionAdapter):
                    with self.timer('encode_clip_vision_embeds'):
                        if has_clip_image:
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                clip_images.detach().to(self.device_torch, dtype=dtype),
                                is_training=True,
                                has_been_preprocessed=True
                            )
                        else:
                            # just do a blank one
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                torch.zeros(
                                    (noisy_latents.shape[0], 3, 512, 512),
                                    device=self.device_torch, dtype=dtype
                                ),
                                is_training=True,
                                has_been_preprocessed=True,
                                drop=True
                            )
                        # it will be injected into the tokenizer when called
                        self.adapter(conditional_clip_embeds)

                # do the custom adapter after the prior prediction
                if self.adapter and isinstance(self.adapter, CustomAdapter) and (has_clip_image or is_reg):
                    quad_count = random.randint(1, 4)
                    self.adapter.train()
                    self.adapter.trigger_pre_te(
                        tensors_preprocessed=clip_images if not is_reg else None,  # on regs we send none to get random noise
                        is_training=True,
                        has_been_preprocessed=True,
                        quad_count=quad_count,
                        batch_tensor=batch.tensor if not is_reg else None,
                        batch_size=noisy_latents.shape[0]
                    )

                with self.timer('encode_prompt'):
                    unconditional_embeds = None
                    prompt_kwargs = {}
                    if self.sd.encode_control_in_text_embeddings and batch.control_tensor is not None:
                        prompt_kwargs['control_images'] = batch.control_tensor.to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        prompt_kwargs['target_size'] = self.get_batch_target_size(batch)
                    if self.train_config.unload_text_encoder or self.is_caching_text_embeddings:
                        with torch.set_grad_enabled(False):
                            if batch.prompt_embeds is not None:
                                # use the cached embeds
                                conditional_embeds = batch.prompt_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                            else:
                                embeds_to_use = self.cached_blank_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                                if self.cached_trigger_embeds is not None and not is_reg:
                                    embeds_to_use = self.cached_trigger_embeds.clone().detach().to(
                                        self.device_torch, dtype=dtype
                                    )
                                conditional_embeds = concat_prompt_embeds(
                                    [embeds_to_use] * noisy_latents.shape[0]
                                )
                            if self.train_config.do_cfg:
                                unconditional_embeds = self.cached_blank_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                                unconditional_embeds = concat_prompt_embeds(
                                    [unconditional_embeds] * noisy_latents.shape[0]
                                )

                            if self.train_config.diff_output_preservation:
                                if batch.dop_prompt_embeds is not None:
                                    # cached to disk with the trigger word replaced per dataset
                                    self.diff_output_preservation_embeds = batch.dop_prompt_embeds.clone().detach().to(
                                        self.device_torch, dtype=dtype
                                    )
                                else:
                                    # no per item cache, fall back to the class only embeds
                                    self.diff_output_preservation_embeds = self.cached_dop_class_embeds

                            if isinstance(self.adapter, CustomAdapter):
                                self.adapter.is_unconditional_run = False

                    elif grad_on_text_encoder:
                        with torch.set_grad_enabled(True):
                            if isinstance(self.adapter, CustomAdapter):
                                self.adapter.is_unconditional_run = False
                            conditional_embeds = self.sd.encode_prompt(
                                conditioned_prompts, prompt_2,
                                dropout_prob=self.train_config.prompt_dropout_prob,
                                long_prompts=self.do_long_prompts,
                                **prompt_kwargs
                            ).to(
                                self.device_torch,
                                dtype=dtype)

                            if self.train_config.do_cfg:
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = True
                                # todo only do one and repeat it
                                unconditional_embeds = self.sd.encode_prompt(
                                    self.batch_negative_prompt,
                                    self.batch_negative_prompt,
                                    dropout_prob=self.train_config.prompt_dropout_prob,
                                    long_prompts=self.do_long_prompts,
                                    **prompt_kwargs
                                ).to(
                                    self.device_torch,
                                    dtype=dtype)
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = False
                    else:
                        with torch.set_grad_enabled(False):
                            # make sure it is in eval mode
                            if isinstance(self.sd.text_encoder, list):
                                for te in self.sd.text_encoder:
                                    te.eval()
                            else:
                                self.sd.text_encoder.eval()
                            if isinstance(self.adapter, CustomAdapter):
                                self.adapter.is_unconditional_run = False
                            if self.sd.encode_control_in_text_embeddings and batch.control_tensor_list is not None:
                                prompt_kwargs['control_images'] = batch.control_tensor_list
                                prompt_kwargs['target_size'] = self.get_batch_target_size(batch)
                            conditional_embeds = self.sd.encode_prompt(
                                conditioned_prompts, prompt_2,
                                dropout_prob=self.train_config.prompt_dropout_prob,
                                long_prompts=self.do_long_prompts,
                                **prompt_kwargs
                            ).to(
                                self.device_torch,
                                dtype=dtype)
                            if self.train_config.do_cfg:
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = True
                                unconditional_embeds = self.sd.encode_prompt(
                                    self.batch_negative_prompt,
                                    dropout_prob=self.train_config.prompt_dropout_prob,
                                    long_prompts=self.do_long_prompts,
                                    **prompt_kwargs
                                ).to(
                                    self.device_torch,
                                    dtype=dtype)
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = False
                            
                            if self.train_config.diff_output_preservation:
                                # datasets can have their own trigger words, replace per item
                                def replace_trigger_with_class(prompt, file_item):
                                    trigger = file_item.trigger_word if file_item.trigger_word is not None else self.trigger_word
                                    if trigger is None:
                                        return prompt
                                    return prompt.replace(trigger, self.train_config.diff_output_preservation_class)
                                dop_prompts = [replace_trigger_with_class(p, fi) for p, fi in zip(conditioned_prompts, batch.file_items)]
                                dop_prompts_2 = None
                                if prompt_2 is not None:
                                    dop_prompts_2 = [replace_trigger_with_class(p, fi) for p, fi in zip(prompt_2, batch.file_items)]
                                self.diff_output_preservation_embeds = self.sd.encode_prompt(
                                    dop_prompts, dop_prompts_2,
                                    dropout_prob=self.train_config.prompt_dropout_prob,
                                    long_prompts=self.do_long_prompts,
                                    **prompt_kwargs
                                ).to(
                                    self.device_torch,
                                    dtype=dtype)
                        # detach the embeddings
                        conditional_embeds = conditional_embeds.detach()
                        if self.train_config.do_cfg:
                            unconditional_embeds = unconditional_embeds.detach()
                    
                    if self.decorator:
                        conditional_embeds.text_embeds = self.decorator(
                            conditional_embeds.text_embeds
                        )
                        if self.train_config.do_cfg:
                            unconditional_embeds.text_embeds = self.decorator(
                                unconditional_embeds.text_embeds, 
                                is_unconditional=True
                            )

                # flush()
                pred_kwargs = {}

                if has_adapter_img:
                    if (self.adapter and isinstance(self.adapter, T2IAdapter)) or (
                            self.assistant_adapter and isinstance(self.assistant_adapter, T2IAdapter)):
                        with torch.set_grad_enabled(self.adapter is not None):
                            adapter = self.assistant_adapter if self.assistant_adapter is not None else self.adapter
                            adapter_multiplier = get_adapter_multiplier()
                            with self.timer('encode_adapter'):
                                down_block_additional_residuals = adapter(adapter_images)
                                if self.assistant_adapter:
                                    # not training. detach
                                    down_block_additional_residuals = [
                                        sample.to(dtype=dtype).detach() * adapter_multiplier for sample in
                                        down_block_additional_residuals
                                    ]
                                else:
                                    down_block_additional_residuals = [
                                        sample.to(dtype=dtype) * adapter_multiplier for sample in
                                        down_block_additional_residuals
                                    ]

                                pred_kwargs['down_intrablock_additional_residuals'] = down_block_additional_residuals

                if self.adapter and isinstance(self.adapter, IPAdapter):
                    with self.timer('encode_adapter_embeds'):
                        # number of images to do if doing a quad image
                        quad_count = random.randint(1, 4)
                        image_size = self.adapter.input_size
                        if has_clip_image_embeds:
                            # todo handle reg images better than this
                            if is_reg:
                                # get unconditional image embeds from cache
                                embeds = [
                                    load_file(random.choice(batch.clip_image_embeds_unconditional)) for i in
                                    range(noisy_latents.shape[0])
                                ]
                                conditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                    embeds,
                                    quad_count=quad_count
                                )

                                if self.train_config.do_cfg:
                                    embeds = [
                                        load_file(random.choice(batch.clip_image_embeds_unconditional)) for i in
                                        range(noisy_latents.shape[0])
                                    ]
                                    unconditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                        embeds,
                                        quad_count=quad_count
                                    )

                            else:
                                conditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                    batch.clip_image_embeds,
                                    quad_count=quad_count
                                )
                                if self.train_config.do_cfg:
                                    unconditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                        batch.clip_image_embeds_unconditional,
                                        quad_count=quad_count
                                    )
                        elif is_reg:
                            # we will zero it out in the img embedder
                            clip_images = torch.zeros(
                                (noisy_latents.shape[0], 3, image_size, image_size),
                                device=self.device_torch, dtype=dtype
                            ).detach()
                            # drop will zero it out
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                clip_images,
                                drop=True,
                                is_training=True,
                                has_been_preprocessed=False,
                                quad_count=quad_count
                            )
                            if self.train_config.do_cfg:
                                unconditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                    torch.zeros(
                                        (noisy_latents.shape[0], 3, image_size, image_size),
                                        device=self.device_torch, dtype=dtype
                                    ).detach(),
                                    is_training=True,
                                    drop=True,
                                    has_been_preprocessed=False,
                                    quad_count=quad_count
                                )
                        elif has_clip_image:
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                clip_images.detach().to(self.device_torch, dtype=dtype),
                                is_training=True,
                                has_been_preprocessed=True,
                                quad_count=quad_count,
                                # do cfg on clip embeds to normalize the embeddings for when doing cfg
                                # cfg_embed_strength=3.0 if not self.train_config.do_cfg else None
                                # cfg_embed_strength=3.0 if not self.train_config.do_cfg else None
                            )
                            if self.train_config.do_cfg:
                                unconditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                    clip_images.detach().to(self.device_torch, dtype=dtype),
                                    is_training=True,
                                    drop=True,
                                    has_been_preprocessed=True,
                                    quad_count=quad_count
                                )
                        else:
                            print_acc("No Clip Image")
                            print_acc([file_item.path for file_item in batch.file_items])
                            raise ValueError("Could not find clip image")

                    if not self.adapter_config.train_image_encoder:
                        # we are not training the image encoder, so we need to detach the embeds
                        conditional_clip_embeds = conditional_clip_embeds.detach()
                        if self.train_config.do_cfg:
                            unconditional_clip_embeds = unconditional_clip_embeds.detach()

                    with self.timer('encode_adapter'):
                        self.adapter.train()
                        conditional_embeds = self.adapter(
                            conditional_embeds.detach(),
                            conditional_clip_embeds,
                            is_unconditional=False
                        )
                        if self.train_config.do_cfg:
                            unconditional_embeds = self.adapter(
                                unconditional_embeds.detach(),
                                unconditional_clip_embeds,
                                is_unconditional=True
                            )
                        else:
                            # wipe out unconsitional
                            self.adapter.last_unconditional = None

                if self.adapter and isinstance(self.adapter, ReferenceAdapter):
                    # pass in our scheduler
                    self.adapter.noise_scheduler = self.lr_scheduler
                    if has_clip_image or has_adapter_img:
                        img_to_use = clip_images if has_clip_image else adapter_images
                        # currently 0-1 needs to be -1 to 1
                        reference_images = ((img_to_use - 0.5) * 2).detach().to(self.device_torch, dtype=dtype)
                        self.adapter.set_reference_images(reference_images)
                        self.adapter.noise_scheduler = self.sd.noise_scheduler
                    elif is_reg:
                        self.adapter.set_blank_reference_images(noisy_latents.shape[0])
                    else:
                        self.adapter.set_reference_images(None)

                if self.train_config.do_guidance_loss and isinstance(self.train_config.guidance_loss_target, list):
                    batch_size = noisy_latents.shape[0]
                    # update the guidance value, random float between guidance_loss_target[0] and guidance_loss_target[1]
                    # sample before the prior prediction so the prior, main, uncond, and
                    # preservation passes all run at the same guidance values
                    self._guidance_loss_target_batch = [
                        random.uniform(
                            self.train_config.guidance_loss_target[0],
                            self.train_config.guidance_loss_target[1]
                        ) for _ in range(batch_size)
                    ]

                prior_pred = None

                do_inverted_masked_prior = False
                if self.train_config.inverted_mask_prior and batch.mask_tensor is not None:
                    do_inverted_masked_prior = True

                do_correct_pred_norm_prior = self.train_config.correct_pred_norm

                do_guidance_prior = False

                if batch.unconditional_latents is not None:
                    # for this not that, we need a prior pred to normalize
                    guidance_type: GuidanceType = batch.file_items[0].dataset_config.guidance_type
                    if guidance_type == 'tnt':
                        do_guidance_prior = True

                if ((
                        has_adapter_img and self.assistant_adapter and match_adapter_assist) or self.do_prior_prediction or do_guidance_prior or do_reg_prior or do_reg_consistency or do_inverted_masked_prior or self.train_config.correct_pred_norm):
                    with self.timer('prior predict'):
                        prior_embeds_to_use = conditional_embeds
                        # use diff_output_preservation embeds if doing dfe
                        if self.train_config.diff_output_preservation:
                            prior_embeds_to_use = self.diff_output_preservation_embeds.expand_to_batch(noisy_latents.shape[0])
                        
                        if self.train_config.blank_prompt_preservation:
                            blank_embeds = self.cached_blank_embeds.clone().detach().to(
                                self.device_torch, dtype=dtype
                            )
                            prior_embeds_to_use = concat_prompt_embeds(
                                [blank_embeds] * noisy_latents.shape[0]
                            )
                        
                        is_dopsd = getattr(self.sd, 'dopsd_self_ref', False)
                        if is_dopsd:
                            # teacher embeds: caption + vision block naming the item as its own reference
                            if batch.dopsd_prompt_embeds is None:
                                raise ValueError(
                                    "D-OPSD requires cached text embeddings; enable "
                                    "train.cache_text_embeddings"
                                )
                            prior_embeds_to_use = batch.dopsd_prompt_embeds.clone().detach().to(
                                self.device_torch, dtype=dtype
                            )
                            batch.dopsd_teacher_pass = True

                        prior_pred = self.get_prior_prediction(
                            noisy_latents=noisy_latents,
                            conditional_embeds=prior_embeds_to_use,
                            match_adapter_assist=match_adapter_assist,
                            network_weight_list=network_weight_list,
                            timesteps=timesteps,
                            pred_kwargs=pred_kwargs,
                            noise=noise,
                            batch=batch,
                            unconditional_embeds=unconditional_embeds,
                            conditioned_prompts=conditioned_prompts
                        )
                        if is_dopsd:
                            batch.dopsd_teacher_pass = False
                        if prior_pred is not None:
                            # a DTO prior pred keeps its audio extras through detach
                            prior_pred = prior_pred.detach()

                # do the custom adapter after the prior prediction
                if self.adapter and isinstance(self.adapter, CustomAdapter) and (has_clip_image or self.adapter_config.type in ['llm_adapter', 'text_encoder']):
                    quad_count = random.randint(1, 4)
                    self.adapter.train()
                    conditional_embeds = self.adapter.condition_encoded_embeds(
                        tensors_0_1=clip_images,
                        prompt_embeds=conditional_embeds,
                        is_training=True,
                        has_been_preprocessed=True,
                        quad_count=quad_count
                    )
                    if self.train_config.do_cfg and unconditional_embeds is not None:
                        unconditional_embeds = self.adapter.condition_encoded_embeds(
                            tensors_0_1=clip_images,
                            prompt_embeds=unconditional_embeds,
                            is_training=True,
                            has_been_preprocessed=True,
                            is_unconditional=True,
                            quad_count=quad_count
                        )

                if self.adapter and isinstance(self.adapter, CustomAdapter) and batch.extra_values is not None:
                    self.adapter.add_extra_values(batch.extra_values.detach())

                    if self.train_config.do_cfg:
                        self.adapter.add_extra_values(torch.zeros_like(batch.extra_values.detach()),
                                                      is_unconditional=True)

                if has_adapter_img:
                    if (self.adapter and isinstance(self.adapter, ControlNetModel)) or (
                            self.assistant_adapter and isinstance(self.assistant_adapter, ControlNetModel)):
                        if self.train_config.do_cfg:
                            raise ValueError("ControlNetModel is not supported with CFG")
                        with torch.set_grad_enabled(self.adapter is not None):
                            adapter: ControlNetModel = self.assistant_adapter if self.assistant_adapter is not None else self.adapter
                            adapter_multiplier = get_adapter_multiplier()
                            with self.timer('encode_adapter'):
                                # add_text_embeds is pooled_prompt_embeds for sdxl
                                added_cond_kwargs = {}
                                if self.sd.is_xl:
                                    added_cond_kwargs["text_embeds"] = conditional_embeds.pooled_embeds
                                    added_cond_kwargs['time_ids'] = self.sd.get_time_ids_from_latents(noisy_latents)
                                down_block_res_samples, mid_block_res_sample = adapter(
                                    noisy_latents,
                                    timesteps,
                                    encoder_hidden_states=conditional_embeds.text_embeds,
                                    controlnet_cond=adapter_images,
                                    conditioning_scale=1.0,
                                    guess_mode=False,
                                    added_cond_kwargs=added_cond_kwargs,
                                    return_dict=False,
                                )
                                pred_kwargs['down_block_additional_residuals'] = down_block_res_samples
                                pred_kwargs['mid_block_additional_residual'] = mid_block_res_sample
                
                self.before_unet_predict()
                
                if unconditional_embeds is not None:
                    unconditional_embeds = unconditional_embeds.to(self.device_torch, dtype=dtype).detach()
                with self.timer('condition_noisy_latents'):
                    # do it for the model
                    noisy_latents = self.sd.condition_noisy_latents(noisy_latents, batch)
                    if self.adapter and isinstance(self.adapter, CustomAdapter):
                        noisy_latents = self.adapter.condition_noisy_latents(noisy_latents, batch)
                
                effective_timestep_type = getattr(batch, "effective_timestep_type", self.train_config.timestep_type)
                if effective_timestep_type == 'next_sample':
                    with self.timer('next_sample_step'):
                        with torch.no_grad():
                            
                            stepped_timestep_indicies = [self.sd.noise_scheduler.index_for_timestep(t) + 1 for t in timesteps]
                            stepped_timesteps = [self.sd.noise_scheduler.timesteps[x] for x in stepped_timestep_indicies]
                            stepped_timesteps = torch.stack(stepped_timesteps, dim=0)
                            
                            # do a sample at the current timestep and step it, then determine new noise
                            next_sample_pred = self.predict_noise(
                                noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                                timesteps=timesteps,
                                conditional_embeds=conditional_embeds.to(self.device_torch, dtype=dtype),
                                unconditional_embeds=unconditional_embeds,
                                batch=batch,
                                **pred_kwargs
                            )
                            stepped_latents = self.sd.step_scheduler(
                                next_sample_pred,
                                noisy_latents,
                                timesteps,
                                self.sd.noise_scheduler
                            )
                            # stepped latents is our new noisy latents. Now we need to determine noise in the current sample
                            noisy_latents = stepped_latents
                            original_samples = batch.latents.to(self.device_torch, dtype=dtype)
                            # todo calc next timestep, for now this may work as it
                            t_01 = (stepped_timesteps / 1000).to(original_samples.device)
                            if len(stepped_latents.shape) == 4:
                                t_01 = t_01.view(-1, 1, 1, 1)
                            elif len(stepped_latents.shape) == 5:
                                t_01 = t_01.view(-1, 1, 1, 1, 1)
                            else:
                                raise ValueError("Unknown stepped latents shape", stepped_latents.shape)
                            next_sample_noise = (stepped_latents - (1.0 - t_01) * original_samples) / t_01
                            noise = next_sample_noise
                            timesteps = stepped_timesteps
                # do a prior pred if we have an unconditional image, we will swap out the giadance later
                if batch.unconditional_latents is not None or self.do_guided_loss:
                    # do guided loss
                    loss = self.get_guided_loss(
                        noisy_latents=noisy_latents,
                        conditional_embeds=conditional_embeds,
                        match_adapter_assist=match_adapter_assist,
                        network_weight_list=network_weight_list,
                        timesteps=timesteps,
                        pred_kwargs=pred_kwargs,
                        batch=batch,
                        noise=noise,
                        unconditional_embeds=unconditional_embeds,
                        mask_multiplier=mask_multiplier,
                        prior_pred=prior_pred,
                    )
                    
                elif self.train_config.loss_type == 'mean_flow':
                    loss = self.get_mean_flow_loss(
                        noisy_latents=noisy_latents,
                        conditional_embeds=conditional_embeds,
                        match_adapter_assist=match_adapter_assist,
                        network_weight_list=network_weight_list,
                        timesteps=timesteps,
                        pred_kwargs=pred_kwargs,
                        batch=batch,
                        noise=noise,
                        unconditional_embeds=unconditional_embeds,
                        prior_pred=prior_pred,
                    )
                else:
                    with self.timer('predict_unet'):
                        noise_pred = self.predict_noise(
                            noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                            timesteps=timesteps,
                            conditional_embeds=conditional_embeds.to(self.device_torch, dtype=dtype),
                            unconditional_embeds=unconditional_embeds,
                            batch=batch,
                            is_primary_pred=True,
                            **pred_kwargs
                        )
                    self.after_unet_predict()

                    with self.timer('calculate_loss'):
                        noise = noise.to(self.device_torch, dtype=dtype).detach()
                        prior_to_calculate_loss = prior_pred
                        # if we are doing diff_output_preservation and not noing inverted masked prior
                        # then we need to send none here so it will not target the prior
                        doing_preservation = self.train_config.diff_output_preservation or self.train_config.blank_prompt_preservation
                        if doing_preservation and not do_inverted_masked_prior:
                            prior_to_calculate_loss = None
                        
                        loss = self.calculate_loss(
                            noise_pred=noise_pred,
                            noise=noise,
                            noisy_latents=noisy_latents,
                            timesteps=timesteps,
                            batch=batch,
                            mask_multiplier=mask_multiplier,
                            prior_pred=prior_to_calculate_loss,
                        )
                    
                    if self.train_config.diff_output_preservation or self.train_config.blank_prompt_preservation:
                        with torch.no_grad():
                            if self.train_config.diff_output_preservation:
                                preservation_embeds = self.diff_output_preservation_embeds.expand_to_batch(noisy_latents.shape[0])
                            elif self.train_config.blank_prompt_preservation:
                                blank_embeds = self.cached_blank_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                                preservation_embeds = concat_prompt_embeds(
                                    [blank_embeds] * noisy_latents.shape[0]
                                )
                        preservation_pred = self.predict_noise(
                            noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                            timesteps=timesteps,
                            conditional_embeds=preservation_embeds.to(self.device_torch, dtype=dtype),
                            unconditional_embeds=unconditional_embeds,
                            batch=batch,
                            **pred_kwargs
                        )
                        multiplier = self.train_config.diff_output_preservation_multiplier if self.train_config.diff_output_preservation else self.train_config.blank_prompt_preservation_multiplier
                        preservation_loss = torch.nn.functional.mse_loss(preservation_pred, prior_pred) * multiplier
                        self.additional_logs['loss/normal'] = loss.item()
                        self.additional_logs['loss/preservation'] = preservation_loss.item()

                        # preserve the audio stream of joint audio models too.
                        # Both passes ran on the same noisy audio, so this holds
                        # the audio branch to its base model output.
                        audio_pres = preservation_pred.get('audio') if isinstance(preservation_pred, DTO) else None
                        audio_prior = prior_pred.get('audio') if isinstance(prior_pred, DTO) else None
                        if audio_pres is not None and audio_prior is not None:
                            audio_preservation_loss = torch.nn.functional.mse_loss(
                                audio_pres.float(),
                                audio_prior.float(),
                            ) * multiplier * self.train_config.audio_loss_multiplier
                            self.additional_logs['loss/preservation_audio'] = audio_preservation_loss.item()
                            preservation_loss = preservation_loss + audio_preservation_loss

                        loss = loss + preservation_loss

                    if do_reg_consistency and prior_pred is not None:
                        loss = self._apply_reg_consistency_loss(
                            loss=loss,
                            noise_pred=noise_pred,
                            prior_pred=prior_pred,
                            batch=batch,
                        )

                loss_before_bad_state_guard = loss.detach()
                loss = self._maybe_apply_bad_state_guard_loss(
                    loss=loss,
                    noisy_latents=noisy_latents,
                    conditional_embeds=conditional_embeds,
                    match_adapter_assist=match_adapter_assist,
                    network_weight_list=network_weight_list,
                    timesteps=timesteps,
                    pred_kwargs=pred_kwargs,
                    batch=batch,
                    noise=noise,
                    unconditional_embeds=unconditional_embeds,
                    is_reg=is_reg,
                )

                raw_loss_for_dataset = loss_before_bad_state_guard
                if not torch.isfinite(loss):
                    print_acc("loss is nan")
                    loss = torch.zeros_like(loss).requires_grad_(True)

                with self.timer('backward'):
                    # todo we have multiplier seperated. works for now as res are not in same batch, but need to change
                    loss = loss * loss_multiplier.mean()
                    self._log_loss_by_dataset(
                        batch=batch,
                        effective_loss=loss.detach(),
                        raw_loss=raw_loss_for_dataset,
                    )
                    # IMPORTANT if gradient checkpointing do not leave with network when doing backward
                    # it will destroy the gradients. This is because the network is a context manager
                    # and will change the multipliers back to 0.0 when exiting. They will be
                    # 0.0 for the backward pass and the gradients will be 0.0
                    # I spent weeks on fighting this. DON'T DO IT
                    # with fsdp_overlap_step_with_backward():
                    # if self.is_bfloat:
                    # loss.backward()
                    # else:
                    self.accelerator.backward(loss * accum_scale if accum_scale != 1.0 else loss)

        return loss.detach()
        # flush()

    def hook_train_loop(self, batch: Union[DataLoaderBatchDTO, List[DataLoaderBatchDTO]]):
        if isinstance(batch, list):
            batch_list = batch
        else:
            batch_list = [batch]
        total_loss = None
        self.optimizer.zero_grad()
        # micro-batches per optimizer step: a batch list (gradient_accumulation) or repeated
        # calls (gradient_accumulation_steps). -1 (whole epoch) has no fixed count; left summed.
        n_accum = len(batch_list)
        if self.train_config.gradient_accumulation_steps > 1:
            n_accum *= self.train_config.gradient_accumulation_steps
        accum_scale = 1.0 / n_accum
        for batch in batch_list:
            if self.sd.is_multistage:
                # handle multistage switching
                if self.steps_this_boundary >= self.train_config.switch_boundary_every or self.current_boundary_index not in self.sd.trainable_multistage_boundaries:
                    # iterate to make sure we only train trainable_multistage_boundaries
                    while True:
                        self.steps_this_boundary = 0
                        self.current_boundary_index += 1
                        if self.current_boundary_index >= len(self.sd.multistage_boundaries):
                            self.current_boundary_index = 0
                        if self.current_boundary_index in self.sd.trainable_multistage_boundaries:
                            # if this boundary is trainable, we can stop looking
                            break
            loss = self.train_single_accumulation(batch, accum_scale=accum_scale)
            self.steps_this_boundary += 1
            if total_loss is None:
                total_loss = loss
            else:
                total_loss += loss
            if len(batch_list) > 1 and self.model_config.low_vram:
                torch.cuda.empty_cache()


        if not self.is_grad_accumulation_step:
            # grads of memory-managed (offloaded) params are async D2H copies into
            # pinned tensors; join them before anything on the CPU reads .grad
            sync_grad_transfers()
            # fix this for multi params
            if self.train_config.optimizer != 'adafactor':
                if isinstance(self.params[0], dict):
                    for i in range(len(self.params)):
                        self.accelerator.clip_grad_norm_(self.params[i]['params'], self.train_config.max_grad_norm)
                else:
                    self.accelerator.clip_grad_norm_(self.params, self.train_config.max_grad_norm)
            # only step if we are not accumulating
            with self.timer('optimizer_step'):
                self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=True)
                if self.adapter and isinstance(self.adapter, CustomAdapter):
                    self.adapter.post_weight_update()
            if self.ema is not None:
                with self.timer('ema_update'):
                    self.ema.update()
            self._inject_weight_noise()
        else:
            # gradient accumulation. Just a place for breakpoint
            pass

        # TODO Should we only step scheduler on grad step? If so, need to recalculate last step
        with self.timer('scheduler_step'):
            self.lr_scheduler.step()

        if self.embedding is not None:
            with self.timer('restore_embeddings'):
                # Let's make sure we don't update any embedding weights besides the newly added token
                self.embedding.restore_embeddings()
        if self.adapter is not None and isinstance(self.adapter, ClipVisionAdapter):
            with self.timer('restore_adapter'):
                # Let's make sure we don't update any embedding weights besides the newly added token
                self.adapter.restore_embeddings()

        loss_dict = OrderedDict(
            {'loss': (total_loss / len(batch_list)).item()}
        )

        self.end_of_training_loop()

        return loss_dict
