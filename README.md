# SeqGNN: Hierarchical Graph-Language Models for Sequential Sentence Classification (PAKDD2026)

**Abstract**: Given a sequence of sentences, sequential sentence classification (SSC) assigns a category to each sentence, which can facilitate document understanding tasks. Recent advances in neural language models improve SSC performance by enabling the learning of contextualized representation of sentences that incorporates their semantic content information and the sequential information between sentences. However, these works overlook the high-order structural dependencies between sentences in a constructed graph of sentences and words. In this work, we propose a complex model that integrates graph neural network models with language models for capturing both contextual content information and structural information in a sequence of sentences. We introduce a graph of sentences and words, and graph neural networks are used to model dependencies among them. Extensive experiments on several datasets show the effectiveness of our proposed method for sequential sentence classification.

![model](model.jpeg)

## Environment Installation

Run command below to install python virtual environment:
```
conda env create -f environment.yml
```

## Download Datasets

You can download data from this [Data](https://www.dropbox.com/scl/fo/h94i93n0age5ys1lybggc/AKm0jYDLnOLJHrVo-5TggzE?rlkey=rknhv22wya0qdege1xdeezixe&st=wppu10uy&dl=0) and put it in root directory as belows:
- SeqGNN
    - data
        - CSAbstructs
        - Chemical
        - CODA19
        - NICTA-PIBOSO
        - Pubmed-PICO
    - src

## Run Model

Create a shell script file at root directory with the content below:
```
#! /bin/sh

source activate torch2


datamodule=${1:-CSAbstructs_datamodule}
model=${2:-SeqGNN_GraphConv}

scrn_session="SeqGNN_$datamodule"

export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

screen -dmS $scrn_session python -W ignore src/main.py \
    module=$module \
    datamodule=$datamodule \
    datamodule.seed_sample=$seed \
    trainer.devices=[$gpu] \
    trainer.enable_checkpointing=false \
    trainer.max_epochs=5

screen -r $scrn_session
```

Now you can run the model without activating virtual environment.

## Citation

add bibtex later

## Contact

If you have any question, please contact us via email: ntphuong@nmsu.edu