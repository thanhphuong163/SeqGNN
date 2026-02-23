import logging
from typing import List
import torch
from pytorch_lightning.callbacks import Callback
import hydra
from pathlib import Path
from omegaconf import DictConfig
from pytorch_lightning.loggers import Logger
from torchmetrics import F1Score, ConfusionMatrix
from torch_geometric.utils import degree

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log = logging.getLogger(__name__)

def read_file(path: Path):
    data = []
    with open(path, 'r') as f:
        lines = f.readlines()
        doc = []
        for line in lines:
            # if line == "\n":
            if line.strip() == "":
                data.append(doc)
                doc = []
            else:
                doc.append(line.strip())
    return data

def instantiate_callbacks(callbacks_cfg: DictConfig) -> List[Callback]:
    """Instantiates callbacks from config."""
    callbacks: List[Callback] = []

    if not callbacks_cfg:
        log.warning("Callbacks config is empty.")
        return callbacks

    if not isinstance(callbacks_cfg, DictConfig):
        raise TypeError("Callbacks config must be a DictConfig!")

    for _, cb_conf in callbacks_cfg.items():
        if isinstance(cb_conf, DictConfig) and "_target_" in cb_conf:
            # log.info(f"Instantiating callback <{cb_conf._target_}>")
            callbacks.append(hydra.utils.instantiate(cb_conf))

    return callbacks


def instantiate_loggers(logger_cfg: DictConfig) -> List[Logger]:
    """Instantiates loggers from config."""
    logger: List[Logger] = []

    if not logger_cfg:
        log.warning("Logger config is empty.")
        return logger

    if not isinstance(logger_cfg, DictConfig):
        raise TypeError("Logger config must be a DictConfig!")

    for _, lg_conf in logger_cfg.items():
        if isinstance(lg_conf, DictConfig) and "_target_" in lg_conf:
            # log.info(f"Instantiating logger <{lg_conf._target_}>")
            logger.append(hydra.utils.instantiate(lg_conf))

    return logger

log_dict_params = {
    "prog_bar": False,
    "logger": True,
    "on_step": False,
    "on_epoch": True,
}

class TestCallback(Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        # test_f1 = F1Score(task="multiclass", num_classes=pl_module.num_classes, average="micro")
        torch.set_grad_enabled(False)
        pl_module.eval()
        for batch in trainer.datamodule.test_dataloader():
            input_ids, attention_mask, ys = batch
            test_batch = (
                input_ids.to(device),
                attention_mask.to(device),
                # [theta.to(device) for theta in thetas],
                [y.to(device) for y in ys]
            )
            y = torch.concat(ys, dim=0).to(device)
            logits, loss = pl_module.run_step(test_batch)
            test_metrics = {f"test_{key}": loss[key].detach() for key in loss.keys()}
            preds = torch.argmax(logits, dim=1)
            
            pl_module.test_f1.update(preds, y)
            pl_module.test_confusion_matrix(preds, y)
            test_metrics["test_f1"] = pl_module.test_f1
            pl_module.log_dict(
                test_metrics,
                batch_size=pl_module.n_total_sents,
                **log_dict_params
            )
        log.info(f"test_f1: {pl_module.test_f1.compute()}")
        log.info(f"test confusion matrix: {pl_module.test_confusion_matrix.compute()}")
        # pl_module.test_f1.reset()
        pl_module.test_confusion_matrix.reset()
        torch.set_grad_enabled(True)
        pl_module.train()


class TestMultiTaskCallback(Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        torch.set_grad_enabled(False)
        pl_module.eval()
        for batch, _, _ in trainer.datamodule.test_dataloader():
            # print(batch)
            labels, preds, n_sents = {}, {}, {}
            for task_name, b in batch.items():
                if b is not None:
                    input_ids, attention_mask, ys = b
                    test_batch = (
                        input_ids.to(device),
                        attention_mask.to(device),
                        [y.to(device) for y in ys]
                    )
                    y = torch.concat(ys, dim=0).to(device)
                    labels[task_name] = y
                    n_sents[task_name] = y.shape[0]
                    logits, loss = pl_module.run_step(test_batch, task_name)
                    preds[task_name] = torch.argmax(logits, dim=1)

                    pl_module.test_f1[task_name].update(preds[task_name], labels[task_name])
                    pl_module.log(
                        f"{task_name}_test_f1", pl_module.test_f1[f"{task_name}"],
                        batch_size=n_sents[task_name],
                        **log_dict_params
                    )
                    for key in loss.keys():
                        pl_module.log(
                            f"{task_name}_test_{key}", loss[key],
                            batch_size=n_sents[task_name],
                            **log_dict_params
                        )   

            # pl_module.test_f1.update(preds, labels)
            # test_f1 = pl_module.test_f1.compute()
            # for task_name in batch.keys():
            #     pl_module.log(
            #         f"{task_name}_test_f1", test_f1[f"{task_name}"],
            #         batch_size=n_sents[task_name],
            #         **log_dict_params
            #     )
            #     for key in loss.keys():
            #         pl_module.log(
            #             f"{task_name}_test_{key}", loss[key],
            #             batch_size=n_sents[task_name],
            #             **log_dict_params
            #         )
        # epoch_test_f1 = pl_module.test_f1.compute()
        log.info("")
        for task_name in batch.keys():
            # log.info(f"{task_name} test f1: {epoch_test_f1[task_name]}")
            log.info(f"{task_name} test f1: {pl_module.test_f1[task_name].compute()}")

        torch.set_grad_enabled(True)
        pl_module.train()


class SentTestCallback(Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        # test_f1 = F1Score(task="multiclass", num_classes=pl_module.num_classes, average="micro")
        torch.set_grad_enabled(False)
        pl_module.eval()
        for batch in trainer.datamodule.test_dataloader():
            input_ids, attention_masks, token_type_ids, ys = batch
            test_batch = (
                [input_id.to(pl_module.device) for input_id in input_ids],
                [attention_mask.to(pl_module.device) for attention_mask in attention_masks],
                [token_type_id.to(pl_module.device) for token_type_id in token_type_ids],
                [y.to(pl_module.device) for y in ys]
            )
            y = torch.concat(ys, dim=0).to(pl_module.device)
            logits, loss = pl_module.run_step(test_batch)
            test_metrics = {f"test_{key}": loss[key].detach() for key in loss.keys()}
            preds = torch.argmax(logits, dim=1)
            
            pl_module.test_f1.update(preds, y)
            test_metrics["test_f1"] = pl_module.test_f1
            pl_module.log_dict(
                test_metrics,
                batch_size=pl_module.n_total_sents,
                **log_dict_params
            )
        log.info(f"test_f1: {pl_module.test_f1.compute()}")
        torch.set_grad_enabled(True)
        pl_module.train()