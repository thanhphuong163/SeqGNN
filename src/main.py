import hydra
import json
from hydra.utils import instantiate
import logging
from pathlib import Path
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import LightningDataModule, Trainer, LightningModule
from utils import read_file, instantiate_callbacks, instantiate_loggers, TestCallback

log = logging.getLogger(__name__)

@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    # ic(OmegaConf.to_yaml(cfg))
    callbacks = instantiate_callbacks(cfg.callbacks)
    callbacks += [TestCallback()]
    # ic(len(callbacks))

    loggers = instantiate_loggers(cfg.loggers)

    datamodule: LightningDataModule = instantiate(cfg.datamodule)
    # # datamodule.prepare_data()
    # # datamodule.setup()

    trainer: Trainer = instantiate(cfg.trainer)
    # add _partial_: true in config file
    trainer = trainer(
        callbacks=callbacks,
        logger=loggers,
    )

    lit_module: LightningModule = instantiate(cfg.module)
    
    trainer.fit(
        model=lit_module,
        datamodule=datamodule,
        # ckpt_path=cfg.ckpt_path,
    )

    predictions = trainer.predict(
        model=lit_module,
        datamodule=datamodule,
    )
    log.info(f"len prediction: {len(predictions)}")
    # all_prediction_docs = []
    # for prediction_batch in predictions:
    #     print(prediction_batch)
    #     all_prediction_docs += prediction_batch
    predictions_ts = torch.concat(predictions, dim=0)
    # log.info(f"prediction: {predictions_ts.shape}")
    # log.info(f"prediction: {predictions[0].shape}")
    # docs = read_file(Path("./doc.txt"))
    with open('./docs.json', 'r') as f:
        docs = json.load(f)
    # true_labels = read_file(Path("./seq_SciBERT/true_labels.txt"))
    count = 0
    for doc in docs:
        count += len(doc["doc"])
    log.info(f"total sentences: {count}")
    with open("./pred_label.txt", 'w') as f:
    # with open("./seq_SciBERT/pred_label.txt", 'w') as f:
        i = 0
        for doc in docs:
            for sent, label in zip(doc["doc"], doc["labels"]):
                f.write(f"{predictions_ts[i]}\t{label}\t{sent}\n")
                i += 1
            f.write("\n")

    # trainer.test(
    #     model=lit_module,
    #     datamodule=datamodule,
    #     ckpt_path='best'
    # )

if __name__ == "__main__":
    main()
