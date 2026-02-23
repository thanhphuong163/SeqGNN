import itertools
import pickle
import logging
import math
from icecream import ic
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pytorch_lightning as pl
from torchmetrics import F1Score, ConfusionMatrix
from omegaconf import DictConfig
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, FAConv, GCNConv, ARMAConv, TAGConv, GraphConv
from transformers import BertTokenizer, BertModel

log = logging.getLogger(__name__)
log_dict_params = {
    "prog_bar": False,
    "logger": True,
    "on_step": False,
    "on_epoch": True,
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# %%
class LitModule(pl.LightningModule):
    def __init__(
        self,
        sentSeq_cfg: DictConfig,
        sentTopicGNN_cfg: DictConfig,
        classifier_cfg: DictConfig,
        optimizer_cfg: DictConfig,
    ):
        super(LitModule, self).__init__()
        self.num_classes = classifier_cfg.out_dim

        self.sentSeq = SentGraphBERT(**sentSeq_cfg)

        self.baseGNN = GNN(**sentTopicGNN_cfg)

        self.baseGNN1 = GNN(**sentTopicGNN_cfg)  # (hidden_dim=300, out_channels=300)##
        self.baseGNN2 = GNN(**sentTopicGNN_cfg)  # (hidden_dim=300, out_channels=300)##

        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.layer_norm1 = nn.LayerNorm(768, eps=1e-5, elementwise_affine=False)  # sentTopicGNN_cfg.out_channels)
        self.layer_norm2 = nn.LayerNorm(768, eps=1e-5, elementwise_affine=False)  # sentTopicGNN_cfg.out_channels)
        self.layer_norm3 = nn.LayerNorm(768, eps=1e-5, elementwise_affine=False)  # sentTopicGNN_cfg.out_channels)
        self.layer_norm4 = nn.LayerNorm(768, eps=1e-5, elementwise_affine=False)  # sentTopicGNN_cfg.out_channels)

        self.mlp_classifier = nn.Sequential()
        for i in range(len(classifier_cfg.hidden_dims[:-1])):
            self.mlp_classifier.append(
                nn.Linear(
                    classifier_cfg.hidden_dims[i], classifier_cfg.hidden_dims[i + 1]
                )
            )
            self.mlp_classifier.append(
                nn.BatchNorm1d(classifier_cfg.hidden_dims[i + 1])
            )
            self.mlp_classifier.append(nn.ReLU())
        self.mlp_classifier.append(
            nn.Linear(classifier_cfg.hidden_dims[-1], classifier_cfg.out_dim)
        )

        self.optimizer = optim.Adam(
            [
                {"params": self.sentSeq.parameters(), "lr": 1e-5},
                {"params": self.baseGNN.parameters(), "lr": 1e-5},
                {"params": self.baseGNN1.parameters(), "lr": 1e-5},
                {"params": self.layer_norm1.parameters(), "lr": 1e-5},
                {"params": self.layer_norm2.parameters(), "lr": 1e-5},
                {"params": self.layer_norm3.parameters(), "lr": 1e-5},
                {"params": self.layer_norm4.parameters(), "lr": 1e-5},
                {"params": self.mlp_classifier.parameters(), "lr": 1e-4},
            ],
            **optimizer_cfg,
        )

        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.train_f1 = F1Score(
            task="multiclass", num_classes=classifier_cfg.out_dim, average="micro"
        )
        self.val_f1 = F1Score(
            task="multiclass", num_classes=classifier_cfg.out_dim, average="micro"
        )
        self.test_f1 = F1Score(
            task="multiclass", num_classes=classifier_cfg.out_dim, average="micro"
        )
        self.test_confusion_matrix = ConfusionMatrix(task='multiclass', num_classes=classifier_cfg.out_dim)
        self.save_hyperparameters()

    def configure_optimizers(self):
        return self.optimizer

    def construct_homogeneous_no_topic_undirected_graph(self, h_docs):
        # log.info("No topic nodes graph")
        combined_h_docs, sent_edges, sent_edge_weights = (
            self.construct_sent_weighted_edges(h_docs)
        )
        graph = Data(
            x=combined_h_docs,
            edge_index=sent_edges,
            edge_attr=sent_edge_weights,
        )
        return graph

    def construct_token_level_undirected_graph(self, h_docs):
        # log.info("No topic nodes graph")
        combined_h_docs, sent_edges, sent_edge_weights, sep_ids = (
            self.construct_word_sent_level_graph(h_docs)
        )
        graph = Data(
            x=combined_h_docs,
            edge_index=sent_edges,
            edge_attr=sent_edge_weights,
        )
        return graph, combined_h_docs, sep_ids

    def construct_sent_weighted_edges(self, h_docs):
        src_ids, dst_ids = [], []
        start_id = 0
        for h_doc in h_docs:
            n_sents = h_doc.shape[0]
            src_ = list(
                itertools.chain.from_iterable(
                    [[i + start_id] * (n_sents - 1) for i in range(n_sents)]
                )
            )
            dst_ = list(
                itertools.chain.from_iterable(
                    [
                        [j + start_id for j in range(n_sents) if j != i]
                        for i in range(n_sents)
                    ]
                )
            )
            src_ids += src_ + dst_
            dst_ids += dst_ + src_
            start_id += n_sents
        edge_index = torch.tensor([src_ids, dst_ids], device=device)
        combined_h_docs = torch.concat(h_docs, dim=0)
        src_features = torch.index_select(combined_h_docs, index=edge_index[0], dim=0)
        dst_features = torch.index_select(combined_h_docs, index=edge_index[1], dim=0)
        edge_weights = F.cosine_similarity(src_features, dst_features, dim=1).reshape(
            -1, 1
        )
        edge_weights = edge_weights + 2
        return combined_h_docs, edge_index, edge_weights

    def construct_word_sent_level_graph(self, h_docs):
        src_ids, dst_ids = [], []
        edge_position_weights = []
        start_id = 0
        all_sep_ids = []
        for h_sents in h_docs:
            sep_ids = []
            for h_sent in h_sents:
                n_tokens = h_sent.shape[0]
                for i in range(n_tokens - 1):
                    src_ids.append(start_id + i)
                    dst_ids.append(start_id + n_tokens - 1)
                    src_ids.append(start_id + n_tokens - 1)
                    dst_ids.append(start_id + i)
                sep_ids.append(start_id + n_tokens - 1)
                start_id += n_tokens

            for i, sep_i in enumerate(sep_ids[:-1]):
                src_ids.append(sep_ids[i])
                dst_ids.append(sep_ids[i+1])
                src_ids.append(sep_ids[i+1])
                dst_ids.append(sep_ids[i])

            all_sep_ids += sep_ids
        edge_index = torch.tensor([src_ids, dst_ids], device=device)
        edge_position_weights = torch.tensor(
            edge_position_weights, device=device
        ).reshape(-1, 1)
        combined_h_docs = torch.concat(
            [torch.concat(h_doc, dim=0) for h_doc in h_docs], dim=0
        )
        src_features = torch.index_select(combined_h_docs, index=edge_index[0], dim=0)
        dst_features = torch.index_select(combined_h_docs, index=edge_index[1], dim=0)
        edge_weights = F.cosine_similarity(src_features, dst_features, dim=1).reshape(
            -1, 1
        )
        return (
            combined_h_docs,
            edge_index,
            edge_weights,
            torch.tensor(all_sep_ids, device=device),
        )

    def forward(self, input_ids, attention_masks):
        # Get sequential sentence embeddings for each document
        h_docs = self.sentSeq(
            input_ids, attention_masks
        )  # h_docs is a list of different-size tensors
        
        graph, combined_h_docs, sep_ids = self.construct_token_level_undirected_graph(
            h_docs
        )
        norm_x = self.layer_norm1(graph.x)

        h_out = self.baseGNN(
            norm_x, graph.edge_index, graph.edge_attr
        )
        h_addnorm_out = self.relu1(
            self.layer_norm2(norm_x + h_out)
        )

        h_out1 = self.baseGNN1(h_addnorm_out, graph.edge_index, graph.edge_attr)
        h_addnorm_out = self.relu2(
            self.layer_norm3(h_addnorm_out + h_out1)
        )

        h_out2 = self.baseGNN2(h_addnorm_out, graph.edge_index, graph.edge_attr)
        h_addnorm_out = self.layer_norm4(h_addnorm_out + h_out2)

        h_addnorm_out = torch.index_select(h_addnorm_out, dim=0, index=sep_ids)

        logits = self.mlp_classifier(h_addnorm_out)
        return logits

    def run_step(self, batch):
        input_ids, attention_masks, intent_label = batch
        intent_label = torch.concat(intent_label, dim=0)
        self.n_total_sents = intent_label.shape[0]
        logits = self.forward(input_ids, attention_masks)
        loss = self.loss_fn(logits, intent_label)
        return (
            logits,
            {"loss": loss},
        )

    def training_step(self, batch, _):
        y = batch[-1]
        y = torch.concat(y, dim=0)
        logits, loss = self.run_step(batch)
        train_metrics = {f"train_{key}": loss[key] for key in loss.keys()}

        preds = torch.argmax(logits, dim=1)

        self.train_f1.update(preds, y)
        train_metrics["train_f1"] = self.train_f1

        self.log_dict(train_metrics, batch_size=self.n_total_sents, **log_dict_params)
        return {"loss": loss["loss"]}

    def validation_step(self, batch, _):
        val_y = batch[-1]
        # Validation
        val_logits, val_loss = self.run_step(batch)
        valid_metrics = {
            f"valid_{key}": val_loss[key].detach() for key in val_loss.keys()
        }
        preds = torch.argmax(val_logits, dim=1)
        val_y = torch.concat(val_y, dim=0)
        self.val_f1.update(preds, val_y)
        valid_metrics["valid_f1"] = self.val_f1

        self.log_dict(valid_metrics, batch_size=self.n_total_sents, **log_dict_params)
    
    def predict_step(self, batch, _):
        pred_logits, pred_loss = self.run_step(batch)
        preds = torch.argmax(pred_logits, dim=1)
        return preds


class SentGraphBERT(nn.Module):
    def __init__(
        self,
        bert_cfg,
        trainable=False,
    ):
        super(SentGraphBERT, self).__init__()
        ic(f"Creating SentSeq: {bert_cfg.bert_model_name}")
        self.bert_cfg = bert_cfg
        self.trainable = trainable

        self.bert = BertModel.from_pretrained(self.bert_cfg.bert_model_name)
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_cfg.bert_model_name)

        if not self.trainable:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(self, input_ids_bert, attention_mask_bert):
        ## for L
        N = input_ids_bert.shape[0]
        outputs = self.bert(
            input_ids=input_ids_bert, attention_mask=attention_mask_bert
        )
        last_hidden_state = outputs[0]  # las_hidden; Nxmax_wordsxhidden
        out_h_docs = []

        for doc_idx in range(N):
            embeddings_sent = []
            start = 1
            for i, token_id in enumerate(input_ids_bert[doc_idx]):
                if token_id == self.tokenizer.sep_token_id:
                    embeddings_sent.append(last_hidden_state[doc_idx][start : i + 1])
                    start = i + 1
            out_h_docs.append(embeddings_sent)

        return out_h_docs


class SentSeq(nn.Module):
    def __init__(
        self,
        bert_cfg,
        hidden_size,
        num_intents,
        max_word_sent,
        embed_size,
        n_layers=1,
        dropout=0,
        trainable=False,
    ):
        super(SentSeq, self).__init__()
        ic(f"Creating SentSeq: {bert_cfg.bert_model_name}")
        self.bert_cfg = bert_cfg
        self.categorical_dims_sent = 2
        self.categorical_dims_doc = num_intents
        self.max_word_sent = max_word_sent

        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.embed_size = embed_size
        self.trainable = trainable

        self.bert = BertModel.from_pretrained(self.bert_cfg.bert_model_name)
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_cfg.bert_model_name)

        if not self.trainable:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(self, input_ids_bert, attention_mask_bert):
        ## for L
        N = input_ids_bert.shape[0]
        outputs = self.bert(
            input_ids=input_ids_bert, attention_mask=attention_mask_bert
        )
        last_hidden_state = outputs[0]  # las_hidden; Nxmax_wordsxhidden
        out_h_docs = []
        total_sents = []

        for doc_idx in range(N):
            mask_sep = input_ids_bert[doc_idx] == self.tokenizer.sep_token_id
            mask_cls = input_ids_bert[doc_idx] == self.tokenizer.cls_token_id
            out_each_sent = last_hidden_state[doc_idx][mask_sep]
            cls_emb = last_hidden_state[doc_idx][mask_cls]
            total_sent = mask_sep.sum()
            total_sents.append(total_sent)

            ## add start token to doc
            final_feat = torch.cat([cls_emb, out_each_sent], 0)
            out_h_docs.append(final_feat[:-1, :])

        return out_h_docs


# %%
class GNN(nn.Module):
    def __init__(self, hidden_dim, out_channels):
        super().__init__()
        ic("Creating GNN")
        self.hidden_dim = hidden_dim
        self.out_channels = out_channels

        self.gcnConv1 = GraphConv(  # work
            in_channels=-1,
            out_channels=self.out_channels,
            aggr="add",
        )

    def forward(self, x, edge_index, edge_attr):
        h = self.gcnConv1(x, edge_index=edge_index)
        return h
