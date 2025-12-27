"""Run this script with 'torchrun'."""

import logging
import sys
from os import listdir
from os.path import join
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import wandb
from packaging import version
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.utils.data import DataLoader 

from olmo.config import CheckpointType, TrainConfig
from olmo.eval import build_loss_evaluators, build_inf_evaluators
from olmo.exceptions import OLMoCliError, OLMoConfigurationError
from olmo.model import Molmo
from olmo.optim import BoltOnWarmupScheduler, build_optimizer, build_scheduler, \
    build_multimodal_scheduler
from olmo.torch_util import (
    barrier,
    get_default_device,
    get_global_rank,
    get_local_rank,
    get_local_world_size,
    get_world_size,
    peak_gpu_memory,
    seed_all,
    freeze_parameters_by_name,
)
from olmo.train import Trainer
from olmo.util import (
    add_cached_path_clients,
    clean_opt,
    log_extra_field,
    prepare_cli_environment,
)
from omegaconf import OmegaConf

# [Added] Modules for custom data loading
from olmo.data.collator import MMCollator
from olmo.data.data_formatter import DataFormatter
from olmo.data.model_preprocessor import Preprocessor, MultiModalPreprocessor, load_image
import json
import os
import time
import random
import numpy as np
from PIL import Image as PILImage
import traceback
import ast

log = logging.getLogger("train")

# ==================================================================================
# [Custom Classes] Classes related to data loading
# ==================================================================================

class SafeDataFormatter(DataFormatter):
    def get_system_prompt(self, style, for_inference, messages, rng=None):
        if style is None:
            style = "User"
        return super().get_system_prompt(style, for_inference, messages, rng)

class CustomPreprocessor(Preprocessor):
    def __call__(self, example, rng=np.random):
        example = dict(example)
        if "image" in example:
            img_input = example["image"]
            try:
                if isinstance(img_input, list):
                    image = [load_image(img) for img in img_input]
                else:
                    image = load_image(img_input)
            except Exception as e:
                raise ValueError(f"Could not load image: {example['image']}") from e
            example["image"] = image
        else:
            image = None

        messages, formatter_metadata = self.formater(example, self.is_training, self.for_inference, rng)
        
        if self.shuffle_messages and isinstance(messages[0], list):
            rng.shuffle(messages)
            
        batch = self.mm_preprocessor(
            image,
            messages,
            weight=example.get("weight"),
            rng=rng,
            is_training=self.is_training,
            require_image_features=self.require_image_features
        )
        
        if formatter_metadata is None:
            formatter_metadata = {}
        if self.include_image and image is not None:
            formatter_metadata["image"] = image
        
        if image is not None:
            if isinstance(image, list):
                h, w = image[0].shape[:2]
            else:
                h, w = image.shape[:2]
            formatter_metadata["image_size"] = (w, h)
            
        if "metadata" in example or formatter_metadata:
            metadata = example.get("metadata", {})
            if formatter_metadata:
                metadata.update(formatter_metadata)
            batch["metadata"] = metadata
            
        return batch

class LazyMolmoDataset(torch.utils.data.Dataset):
    def __init__(self, json_path, data_root, preprocessor):
        self.data_root = data_root
        self.preprocessor = preprocessor
        
        log.info(f"Loading Metadata from: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.list_data_dict = json.load(f)
        log.info(f"Loaded {len(self.list_data_dict)} examples.")

    def __len__(self):
        return len(self.list_data_dict)
        
    @property
    def total_size(self):
        return len(self.list_data_dict)

    def __getitem__(self, i):
        if isinstance(i, list):
            i = i[0]
            
        max_retries = 10
        for attempt in range(max_retries):
            try:
                return self._get_item(i)
            except Exception as e:
                if attempt == 0:
                    pass 
                i = random.randint(0, len(self.list_data_dict) - 1)
                time.sleep(0.01)
        raise RuntimeError(f"Failed to fetch valid data after {max_retries} retries.")

    def _get_item(self, i):
        item = self.list_data_dict[i]
        
        conversations = item.get("conversations", [])
        if isinstance(conversations, str):
            try: conversations = json.loads(conversations)
            except: 
                try: conversations = ast.literal_eval(conversations)
                except: pass 
        
        if isinstance(conversations, list) and len(conversations) > 0 and isinstance(conversations[0], str):
             try: conversations = [ast.literal_eval(msg) if isinstance(msg, str) else msg for msg in conversations]
             except: pass

        formatted_messages = []
        for msg in conversations:
            if not isinstance(msg, dict): continue
            content = msg.get("value", msg.get("content", ""))
            content = content.replace("<image>\n", "").replace("<image>", "").strip()
            formatted_messages.append(content)

        img_paths = item.get("image", [])
        if isinstance(img_paths, str): img_paths = [img_paths]
            
        loaded_images = []
        for p in img_paths:
            full_path = p if p.startswith("/") else os.path.join(self.data_root, p)
            if not os.path.exists(full_path):
                # Pass if image not found to avoid crash
                pass
            
            try:
                with PILImage.open(full_path) as img:
                    img = img.convert("RGB")
                    loaded_images.append(img)
            except:
                pass

        if len(loaded_images) == 0: loaded_images = None
        elif len(loaded_images) == 1: loaded_images = loaded_images[0]

        example_for_proc = {
            "messages": formatted_messages,
            "image": loaded_images,
            "dataset": "coco_2014_vqa" 
        }
        
        processed_data = self.preprocessor(example_for_proc)
        return processed_data

# ==================================================================================
# [Main Function]
# ==================================================================================

def main(cfg: TrainConfig) -> None:
    if cfg.run_name is None:
        log_extra_field("run_name", cfg.run_name)

    # Sanity check
    if (cfg.reset_optimizer_state or cfg.reset_trainer_state) and cfg.load_path is None:
        log.warning(
            "You want to reset the optimizer or trainer state, but we're not loading from the checkpoint."
        )

    if cfg.load_path is not None and cfg.model.low_cpu_fsdp:
        cfg.model.low_cpu_fsdp = False
    
    # Set CUDA device.
    torch.cuda.set_device(f"cuda:{get_local_rank()}")
    device = torch.device("cuda")

    barrier()

    if get_global_rank() == 0:
        is_flash = torch.backends.cuda.flash_sdp_enabled()
        log.info(f"Flash Attention Enabled: {is_flash}")

    # Fill some configuration options.
    cfg.model.precision = cfg.precision
    cfg.device_train_batch_size = cfg.global_train_batch_size // get_world_size()
    cfg.device_train_grad_accum = cfg.device_train_batch_size // cfg.device_train_microbatch_size

    # Display and save configuration.
    if get_global_rank() == 0:
        log.info("Configuration loaded.")
        if not cfg.dry_run and (cfg.load_path is None or Path(cfg.load_path).parent != Path(cfg.save_folder)):
            save_path = Path(cfg.save_folder) / "config.yaml"
            if not save_path.is_file() or cfg.save_overwrite:
                save_path.parent.mkdir(exist_ok=True, parents=True)
                cfg.save(save_path)

    barrier()

    # Maybe start W&B run.
    if cfg.wandb is not None and (get_global_rank() == 0 or not cfg.wandb.rank_zero_only):
        wandb_dir = Path(cfg.save_folder) / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)
        
        project_name = cfg.wandb.project if cfg.wandb.project else os.environ.get("WANDB_PROJECT", "molmo-finetuning")
        group_name = cfg.wandb.group if cfg.wandb.group else "molmo-run"
        
        wandb.init(
            dir=str(wandb_dir),
            project=project_name,
            entity=cfg.wandb.entity,
            group=group_name,
            name=cfg.wandb.name,
            tags=cfg.wandb.tags,
            config=OmegaConf.to_container(OmegaConf.create(cfg.asdict(exclude=["wandb"]))),
            resume="allow"
        )

    barrier()
    seed_all(cfg.seed)

    # ----------------------------------------------------------------------
    # [FIX] Construct CUSTOM data loader
    # ----------------------------------------------------------------------
    DATA_ROOT = "/data/shared/Qwen"
    json_path = cfg.data.paths[0] if isinstance(cfg.data.paths, list) else cfg.data.paths
    
    log.info("Building Custom Safe Molmo Preprocessor...")
    v_cfg = cfg.model.vision_backbone
    h, w = cfg.model.llm_patches_per_crop()
    
    if not cfg.model.image_padding_embed: image_padding_mask = None
    elif cfg.model.fix_image_padding: image_padding_mask = 2
    else: image_padding_mask = 1

    data_formatter = SafeDataFormatter(
        prompt_templates=cfg.model.prompt_type,
        message_format=cfg.model.message_formatting,
        system_prompt=cfg.model.system_prompt_kind,
        always_start_with_space=cfg.model.always_start_with_space,
        default_inference_len=cfg.model.default_inference_len
    )

    mm_preprocessor = MultiModalPreprocessor(
        tokenizer=cfg.model.get_tokenizer(),
        normalize=str(v_cfg.image_model_type),
        crop_mode=cfg.model.crop_mode,
        max_crops=cfg.model.max_crops,
        overlap_margins=cfg.model.overlap_margins,
        resize=v_cfg.resize_mode,
        use_col_tokens=cfg.model.use_col_tokens,
        base_image_input_size=v_cfg.image_default_input_size,
        image_pooling_w=cfg.model.image_pooling_w,
        image_pooling_h=cfg.model.image_pooling_h,
        image_token_length_w=w,
        image_token_length_h=h,
        image_patch_size=v_cfg.image_patch_size,
        image_padding_mask=image_padding_mask,
        pad_value=cfg.model.pad_value,
        loss_token_weighting=cfg.model.multi_annotation_weighting,
    )

    preprocessor = CustomPreprocessor(
        formater=data_formatter,
        mm_preprocessor=mm_preprocessor,
        for_inference=False,
        shuffle_messages=cfg.data.shuffle_messages,
        is_training=True,
        require_image_features=True
    )

    dataset = LazyMolmoDataset(json_path, DATA_ROOT, preprocessor)
    
    collator = MMCollator(
        max_sequence_length=cfg.data.sequence_length,
        pad=cfg.data.pad,
        max_crops=cfg.model.max_crops,
        include_metadata=False 
    )

    log.info("Building Native Molmo DataLoader (Lazy Mode)...")
    train_loader = DataLoader(
        dataset,
        batch_size=cfg.device_train_microbatch_size, 
        shuffle=True,
        drop_last=True,
        num_workers=cfg.data.num_workers,
        collate_fn=collator,
        pin_memory=True
    )
    
    # ----------------------------------------------------------------------
    # [FIX] Force Stop Calculation (Based on Dataset Size)
    # Ignore string settings like "1ep" and use the actual item count to determine steps.
    # ----------------------------------------------------------------------
    total_dataset_len = len(dataset)
    global_bs = cfg.global_train_batch_size
    
    # Calculate exact steps for 1 epoch
    steps_per_epoch = total_dataset_len // global_bs
    
    # Convert max_duration to integer steps if needed
    target_steps = steps_per_epoch # Default to 1 epoch
    
    if isinstance(cfg.max_duration, str) and "ep" in cfg.max_duration:
        try:
            epochs = float(cfg.max_duration.replace("ep", ""))
            target_steps = int(steps_per_epoch * epochs)
        except:
            target_steps = steps_per_epoch
    elif isinstance(cfg.max_duration, int):
        target_steps = cfg.max_duration

    # Force overwrite config to prevent infinite loop
    cfg.max_duration = target_steps
    cfg.stop_at = target_steps
    
    if get_global_rank() == 0:
        log.info("================================================================")
        log.info(f"FORCE STOP CONFIGURATION APPLIED")
        log.info(f"   - Dataset Size: {total_dataset_len}")
        log.info(f"   - Global Batch Size: {global_bs}")
        log.info(f"   - Steps per Epoch: {steps_per_epoch}")
        log.info(f"   - Target Duration: {target_steps} steps (Overwriting config)")
        log.info("================================================================")
    
    train_loader.total_size = total_dataset_len
    # ----------------------------------------------------------------------

    # Construct evaluators.
    if cfg.eval_interval > 0 or cfg.eval_on_load:
        evaluators = build_loss_evaluators(cfg, device)
    else:
        evaluators = None
    inf_evaluators = build_inf_evaluators(cfg, device)
    barrier()

    # Initialize the model.
    olmo_model = Molmo(cfg.model)

    # Freeze model components.
    if cfg.model.vision_backbone is not None and not cfg.ft_connector:
        freeze_parameters_by_name(olmo_model, Molmo.get_connector_parameters(), warn=False)
    if cfg.model.vision_backbone is not None and not cfg.ft_vit:
        log.info(f"Freezing vision backbone")
        freeze_parameters_by_name(olmo_model, Molmo.get_vit_parameters(), warn=False)
    if not cfg.ft_llm:
        log.info(f"Freezing LLM")
        freeze_parameters_by_name(olmo_model, Molmo.get_llm_parameters(), warn=False)
    if cfg.ft_embedding != "all":
        if cfg.ft_embedding == "ln_f":
            log.info(f"Freezing LLM: wte.embedding, ff_out")
            freeze_names = ["transformer.wte.embedding", "transformer.wte.weight"]
            freeze_names += ["transformer.ff_out"]
        elif cfg.ft_embedding == "lm_head":
            log.info(f"Freezing LLM: wte.embedding")
            freeze_names = ["transformer.wte.embedding", "transformer.wte.weight"]
        else:
            log.info(f"Freezing LLM: ln_f, ff_out")
            freeze_names = ["transformer.ln_f", "transformer.ff_out"]
        freeze_parameters_by_name(olmo_model, tuple(freeze_names), warn=False)

    olmo_model.set_activation_checkpointing(cfg.activation_checkpointing)

    sync_module_states = True
    if cfg.load_path is None:
        init_weights = False
        if get_local_rank() == 0:
            if cfg.model.init_device == "meta":
                olmo_model.to_empty(device="cpu")
            if cfg.initial_model_checkpoint:
                ckpt_path = join(cfg.initial_model_checkpoint, "model.pt")
                try:
                    state_dict = torch.load(ckpt_path, map_location="cpu")
                    olmo_model.load_state_dict(state_dict)
                    del state_dict
                except:
                    log.warning("Could not load initial checkpoint model.pt. Relying on FSDP init.")
            else:
                olmo_model.reset_with_pretrained_weights()
    else:
        init_weights = True

    log.info(f"Total number of parameters: {olmo_model.num_params():,d}")
    log.info(f"Peak GPU Memory (MB) before FSDP: {int(peak_gpu_memory() or 0)}")

    # Wrap the model in FSDP.
    log.info("Wrapping model with FSDP...")
    wrap_policy = olmo_model.get_fsdp_wrap_policy(cfg.fsdp.wrapping_strategy)

    if init_weights or version.parse(torch.__version__) >= version.parse("2.1.0"):
        def dummy_init_fn(module: torch.nn.Module) -> None:
            module.to_empty(device=get_default_device(), recurse=False)
        param_init_fn = dummy_init_fn
    else:
        param_init_fn = None

    # Set up device mesh for hybrid sharding
    device_mesh = None
    hybrid_sharding_fsdp_kwargs = {}
    if cfg.fsdp.sharding_strategy in (ShardingStrategy.HYBRID_SHARD, ShardingStrategy._HYBRID_SHARD_ZERO2):
        from torch.distributed.device_mesh import init_device_mesh
        num_model_replicas = cfg.fsdp.hybrid_sharding_num_model_replicas or (
            get_world_size() // get_local_world_size()
        )
        device_mesh = init_device_mesh("cuda", (num_model_replicas, get_world_size() // num_model_replicas))
        hybrid_sharding_fsdp_kwargs["device_mesh"] = device_mesh

    fsdp_model = FSDP(
        olmo_model,
        sharding_strategy=cfg.fsdp.sharding_strategy,
        mixed_precision=cfg.fsdp_precision,
        auto_wrap_policy=wrap_policy,
        use_orig_params=cfg.fsdp.use_orig_params, 
        limit_all_gathers=True,
        device_id=get_local_rank(),
        sync_module_states=sync_module_states,
        param_init_fn=param_init_fn,
        **hybrid_sharding_fsdp_kwargs,
    )

    torch.cuda.empty_cache()
    log.info(f"Peak GPU Memory (MB) after FSDP: {int(peak_gpu_memory() or 0)}")
    
    optim = build_optimizer(cfg, fsdp_model)
    if cfg.model.vision_backbone is not None:
        scheduler = build_multimodal_scheduler(cfg)
    else:
        scheduler = build_scheduler(cfg)

    with Trainer(
        cfg=cfg,
        epoch=cfg.epoch,
        model=olmo_model,
        fsdp_model=fsdp_model,
        optim=optim,
        scheduler=scheduler,
        train_loader=train_loader,
        device=device,
        evaluators=evaluators,
        inference_evaluators=inf_evaluators,
    ) as trainer:
        if not cfg.dry_run and not cfg.no_pre_train_checkpoint and cfg.load_path is None:
            checkpoint_type = (
                CheckpointType.sharded if cfg.save_num_checkpoints_to_keep != 0 else CheckpointType.unsharded
            )
            log.info("Saving pre-train checkpoint...")
            checkpoint_path, local_checkpoint_cache = trainer.save_checkpoint(checkpoint_type=checkpoint_type)
            log.info(f"Checkpoint saved to {checkpoint_path}")
            
            trainer.restore_checkpoint(
                checkpoint_path,
                checkpoint_type=checkpoint_type,
                local_cache=local_checkpoint_cache,
                load_dataloader_state=False,
            )
            trainer.remove_checkpoint(checkpoint_type=checkpoint_type)

        if cfg.load_path is not None:
            log.info(f"Loading checkpoint from {cfg.load_path}...")
            trainer.restore_checkpoint(
                cfg.load_path,
                load_optimizer_state=not cfg.reset_optimizer_state,
                load_trainer_state=not cfg.reset_trainer_state,
                load_dataloader_state=cfg.save_dataloader_state and not cfg.reset_dataloader_state,
                sharded_checkpointer=cfg.load_path_sharded_checkpointer,
            )
            if cfg.reset_optimizer_state and not cfg.reset_trainer_state:
                trainer.scheduler = BoltOnWarmupScheduler.wrap(
                    trainer.scheduler,
                    trainer.global_step,
                    int(trainer.global_step + cfg.scheduler.t_warmup),
                )

        if cfg.force_save_unsharded:
            log.info("Saving unsharded checkpoint...")
            checkpoint_path, _ = trainer.save_checkpoint(checkpoint_type=CheckpointType.unsharded)
            log.info(f"Unsharded checkpoint saved to {checkpoint_path}")

        if cfg.compile is not None:
            trainer.train_batch = torch.compile(trainer.train_batch, **cfg.compile.asdict()) 

        if not cfg.dry_run:
            log.info("Starting training...")
            trainer.fit()
            log.info("Training complete")
        else:
            log.info("Dry run complete")


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError as e:
        print(f"failed to set multiprocessing start method: {e}")
    log.info(f"Multiprocessing start method set to '{mp.get_start_method()}'")

    dist.init_process_group(backend="nccl")
    log.info("Process group initialized")

    prepare_cli_environment()
    log.info("CLI environment prepared")

    add_cached_path_clients()

    try:
        yaml_path, args_list = sys.argv[1], sys.argv[2:]
    except IndexError:
        raise OLMoCliError(f"Usage: {sys.argv[0]} [CONFIG_PATH] [OPTIONS]")

    cfg = TrainConfig.load(yaml_path, [clean_opt(s) for s in args_list])
    main(cfg)