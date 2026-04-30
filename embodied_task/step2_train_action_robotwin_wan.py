import logging
import os
import re
import sys
from pathlib import Path
from time import time
from typing import List, Union

import torch.nn as nn

# This is for using the locally installed repo clone when using slurm
sys.path.insert(0, Path(__file__).absolute().parents[1].as_posix())
from collections import OrderedDict
from copy import deepcopy
from glob import glob

import hydra
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from policy_models.utils.utils import (
    get_git_commit_hash,
    get_last_checkpoint,
    initialize_pretrained_weights,
    print_system_env_info,
)
from pytorch_lightning import Callback, LightningModule, Trainer, seed_everything
from step1_prepare_latent_wan import TensorDataset
from torch.utils.data import DataLoader

# from torch.nn.parallel import DistributedDataParallel as DDP

#################################################################################
#                             Training Helper Functions                         #
#################################################################################


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace("module.", "")
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="[\033[34m%(asctime)s\033[0m] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f"{logging_dir}/log.txt"),
        ],
    )
    logger = logging.getLogger(__name__)
    return logger


def infer_train_steps_from_checkpoint_path(checkpoint_path):
    """
    Infer the train step from legacy checkpoint names like 0015318_0.114.pt.
    """
    stem = Path(checkpoint_path).stem
    step_part = stem.split("_", 1)[0]
    if step_part.isdigit():
        return int(step_part)

    match = re.search(r"\d+", stem)
    if match:
        return int(match.group(0))
    return 0


def atomic_torch_save(obj, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_name(
        f".{checkpoint_path.name}.tmp-{os.getpid()}"
    )
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, checkpoint_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_model_state_dict(model, state_dict):
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        stripped_state_dict = OrderedDict(
            (key.replace("module.", "", 1), value)
            if key.startswith("module.")
            else (key, value)
            for key, value in state_dict.items()
        )
        model.load_state_dict(stripped_state_dict)


def get_optimizer_and_scheduler(model):
    optimizer_config = model.configure_optimizers()
    if isinstance(optimizer_config, dict):
        optimizer = optimizer_config["optimizer"]
        lr_scheduler_config = optimizer_config.get("lr_scheduler", {})
        lr_scheduler = lr_scheduler_config.get("scheduler")
        return optimizer, lr_scheduler
    return optimizer_config, None


def advance_scheduler(lr_scheduler, train_steps):
    if lr_scheduler is None:
        return False
    for _ in range(train_steps):
        lr_scheduler.step()
    return train_steps > 0


def load_resume_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    lr_scheduler,
    ema,
    train_loader_len,
    logger=None,
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(
            f"Resume checkpoint must be a dict containing a 'model' key: {checkpoint_path}"
        )

    load_model_state_dict(model, checkpoint["model"])

    restored_optimizer = False
    if checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        restored_optimizer = True

    restored_scheduler = False
    if checkpoint.get("lr_scheduler") is not None and lr_scheduler is not None:
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        restored_scheduler = True

    restored_ema = False
    if checkpoint.get("ema") is not None:
        ema.load_state_dict(checkpoint["ema"])
        restored_ema = True
    else:
        update_ema(ema, model, decay=0)

    inferred_train_steps = infer_train_steps_from_checkpoint_path(checkpoint_path)
    train_steps = int(checkpoint.get("train_steps", inferred_train_steps) or 0)

    if checkpoint.get("next_epoch") is not None:
        start_epoch = int(checkpoint["next_epoch"])
    elif (
        checkpoint.get("epoch") is not None
        and restored_optimizer
        and restored_scheduler
    ):
        start_epoch = int(checkpoint["epoch"]) + 1
    elif train_loader_len > 0:
        start_epoch = train_steps // train_loader_len
    else:
        start_epoch = 0

    full_resume = restored_optimizer and restored_scheduler
    simulated_scheduler = False
    if not restored_scheduler and train_steps > 0:
        simulated_scheduler = advance_scheduler(lr_scheduler, train_steps)

    resume_mode = "full" if full_resume else "weights_only_legacy"
    scheduler_resume_status = False
    if restored_scheduler:
        scheduler_resume_status = "restored"
    elif simulated_scheduler:
        scheduler_resume_status = "simulated"

    if logger is not None:
        logger.info(f"Resume checkpoint path: {checkpoint_path}")
        logger.info(f"Resume mode: {resume_mode}")
        logger.info(
            f"Resume state: start_epoch={start_epoch}, train_steps={train_steps}"
        )
        logger.info(
            "Resume restored optimizer=%s, lr_scheduler=%s, ema=%s"
            % (
                restored_optimizer,
                scheduler_resume_status,
                restored_ema,
            )
        )

    return {
        "mode": resume_mode,
        "train_steps": train_steps,
        "start_epoch": start_epoch,
        "restored_optimizer": restored_optimizer,
        "restored_scheduler": restored_scheduler,
        "simulated_scheduler": simulated_scheduler,
        "restored_ema": restored_ema,
    }


#################################################################################
#                                  Training Loop                                #
#################################################################################


# @hydra.main(config_path="./policy_conf", config_name="VPP_Calvinabc_train")
def train(cfg: DictConfig) -> None:
    os.environ["HYDRA_FULL_ERROR"] = "1"
    accelerator = Accelerator()
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    device = accelerator.device
    logger = None
    checkpoint_dir = None
    # new added
    torch.set_float32_matmul_precision("medium")

    if accelerator.is_main_process:
        os.makedirs(
            cfg.log_dir, exist_ok=True
        )  # Make results folder (holds all experiment subfolders)
        from datetime import datetime

        uuid = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        # experiment_dir = f"{cfg.log_dir}/{uuid}"  # Create an experiment folder
        experiment_dir = cfg.out_dir
        checkpoint_dir = (
            f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        )
        eval_dir = f"{experiment_dir}/eval"
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(eval_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
        logger.info(f"Training with the following config:\n{OmegaConf.to_yaml(cfg)}")

    #

    train_dataset = TensorDataset(
        dataset_path=cfg.root_data_dir,
        # max_samples=4500, #  debug use
        allow_task=cfg.get("allow_task", None),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,  # __len__
        num_workers=cfg.get("num_workers", 4),
        pin_memory=True,
        drop_last=False,
    )
    print(f"num_workers: {cfg.get('num_workers', 4)}")
    #
    val_dataset = TensorDataset(
        dataset_path=cfg.root_data_dir,
        max_samples=40,
        allow_task=cfg.get("allow_task", None),
    )
    test_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.get("num_workers", 4),
        pin_memory=True,
    )
    # chk = get_last_checkpoint(Path('/home/temp_store/code/calvin_d/logs/runs/2023-09-10/17-52-50/saved_models/epoch=09_eval_lh/avg_seq_len=2.62.ckpt'))
    # Load Model
    model = hydra.utils.instantiate(cfg.model)
    # if "pretrain_chk" in cfg:
    #    initialize_pretrained_weights(model, cfg)

    resume_checkpoint_path = cfg.get("resume_from_checkpoint", None)
    if cfg.get("use_ckpt_path", False) and not resume_checkpoint_path:
        state_dict = torch.load(cfg.ckpt_path, map_location="cpu", weights_only=False)
        # print('state_dict_key:', state_dict['model'].keys())
        print("load_from_ckpt:", cfg.ckpt_path)
        # c = []

        load_model_state_dict(model, state_dict["model"])
    elif cfg.get("use_ckpt_path", False) and resume_checkpoint_path:
        if accelerator.is_main_process:
            logger.info(
                "Ignoring cfg.ckpt_path because resume_from_checkpoint is set."
            )

    model = model.to(device)
    model.process_device()

    if accelerator.is_main_process:
        logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    opt, lr_scheduler = get_optimizer_and_scheduler(model)

    model.on_train_start()
    if accelerator.is_main_process:
        logger.info(f"model parameter init")
    ema = deepcopy(model).to(
        device
    )  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
    ema.eval()

    train_steps = 0
    start_epoch = 0
    if resume_checkpoint_path:
        resume_info = load_resume_checkpoint(
            resume_checkpoint_path,
            model,
            opt,
            lr_scheduler,
            ema,
            len(train_loader),
            logger if accelerator.is_main_process else None,
        )
        train_steps = resume_info["train_steps"]
        start_epoch = resume_info["start_epoch"]

    model.train()
    model, opt, loader = accelerator.prepare(model, opt, train_loader)
    test_loader = accelerator.prepare(test_loader)
    # model = DDP(model, find_unused_parameters=True)

    log_steps = 0
    running_loss = 0
    start_time = time()
    eval_batch = None
    best_eval_loss = 1e8
    avg_loss = 0
    if accelerator.is_main_process:
        logger.info(f"Training for {cfg.max_epochs} epochs...")
        if start_epoch >= cfg.max_epochs:
            logger.info(
                f"start_epoch={start_epoch} is >= max_epochs={cfg.max_epochs}; no training epochs will run."
            )

    for epoch in range(start_epoch, cfg.max_epochs):
        if accelerator.is_main_process:
            logger.info(f"Beginning epoch {epoch}...")
        running_loss = 0

        for idx, data_batch in enumerate(loader):
            with accelerator.autocast():
                loss = model(data_batch)
            opt.zero_grad()
            accelerator.backward(loss)
            opt.step()
            if lr_scheduler is not None:
                lr_scheduler.step()
            update_ema(ema, model)
            running_loss += loss
            log_steps += 1
            train_steps += 1
            if train_steps % cfg.log_every == 0:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                # avg_loss = avg_loss.item() / accelerator.num_processes # why divide?
                avg_loss = avg_loss.item()

                if accelerator.is_main_process:
                    logger.info(
                        f"(step={train_steps:07d}) Train total Loss : {avg_loss:.6f}, Train Steps/Sec: {steps_per_sec:.2f}"
                    )
                # Reset monitoring variables:
                running_loss = 0
                log_steps = 0
                start_time = time()
        if accelerator.is_main_process:
            # total_val_loss = total_val_loss/log_steps
            save_loss = avg_loss if avg_loss != 0 else 100.0
            log_steps = 0
            checkpoint = {
                "checkpoint_version": 2,
                "model": accelerator.unwrap_model(model).state_dict(),
                "optimizer": opt.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict()
                if lr_scheduler is not None
                else None,
                "ema": ema.state_dict(),
                "args": cfg,
                "train_steps": train_steps,
                "epoch": epoch,
                "next_epoch": epoch + 1,
            }
            checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}_{save_loss:.3f}.pt"
            atomic_torch_save(checkpoint, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")
            last_path = f"{checkpoint_dir}/last.pt"
            atomic_torch_save(checkpoint, last_path)

    # Setup accelerator:


def setup_logger(cfg: DictConfig, model: LightningModule):
    """
    Set up the logger (tensorboard or wandb) from hydra config.

    Args:
        cfg: Hydra config
        model: LightningModule

    Returns:
        logger
    """
    pathlib_cwd = Path.cwd()
    if "group" in cfg.logger:
        cfg.logger.group = pathlib_cwd.parent.name
        cfg.logger.name = pathlib_cwd.parent.name + "/" + pathlib_cwd.name
        cfg.logger.id = cfg.logger.name.replace("/", "_")
        train_logger = hydra.utils.instantiate(cfg.logger)
        # train_logger.watch(model)
    else:
        train_logger = hydra.utils.instantiate(cfg.logger)
    return train_logger


if __name__ == "__main__":
    # os.environ["PL_TORCH_DISTRIBUTED_BACKEND"] = "gloo"
    # Set CUDA device IDs

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--root_data_dir", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--custom_dit_path", type=str, default="")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    args = parser.parse_args()

    from hydra import compose, initialize

    with initialize(config_path="./policy_conf", job_name="VPP_wan_train"):
        cfg = compose(config_name="VPP_wan_train")
    cfg.root_data_dir = args.root_data_dir
    cfg.out_dir = args.out_dir
    if args.custom_dit_path:
        cfg.model.custom_dit_path = args.custom_dit_path
    if args.tasks:
        with open_dict(cfg):
            cfg.allow_task = args.tasks
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.max_epochs is not None:
        cfg.max_epochs = args.max_epochs
    if args.resume_from_checkpoint:
        with open_dict(cfg):
            cfg.resume_from_checkpoint = args.resume_from_checkpoint
    print("begin train with ")
    train(cfg)
