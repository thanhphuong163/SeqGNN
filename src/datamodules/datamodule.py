import pickle
import json
import itertools
import logging
import numpy as np
from icecream import ic
from pathlib import Path
from typing import Optional
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from transformers import BertTokenizer
from sklearn.preprocessing import LabelEncoder

log = logging.getLogger(__name__)

class DocDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        seed_sample: int,
        bert_model_name: str,
        mode='train'
    ):
        super().__init__()
        self.mode = mode
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        
        all_abstracts = self.read_file(Path(data_dir)/'abstracts.txt')
        print(len(all_abstracts))
        all_intent_labels = self.read_file(Path(data_dir)/'labels.txt')
        sample_dir = Path(data_dir)/f"sample_seed_{seed_sample}"
        splitted_idx = np.load(sample_dir/"sample_idx.npz")
        
        abstracts, intent_labels = [], []
        if self.mode == 'fit':
            abstracts = [all_abstracts[i] for i in splitted_idx['train_idx']]
            intent_labels = [all_intent_labels[i] for i in splitted_idx['train_idx']]
            # n_abstracts = splitted_idx['train_idx'].shape[0]
            # half_n = int(n_abstracts//2)
            # abstracts = [all_abstracts[i] for i in splitted_idx['train_idx']][:half_n]
            # intent_labels = [all_intent_labels[i] for i in splitted_idx['train_idx']][:half_n]
            tokenized_docs_path = Path(sample_dir)/"tokenized_train.pt"
        elif self.mode == 'val':
            abstracts = [all_abstracts[i] for i in splitted_idx['val_idx']]
            intent_labels = [all_intent_labels[i] for i in splitted_idx['val_idx']]
            tokenized_docs_path = Path(sample_dir)/"tokenized_val.pt"
        else:
            abstracts = [all_abstracts[i] for i in splitted_idx['test_idx']]
            intent_labels = [all_intent_labels[i] for i in splitted_idx['test_idx']]
            tokenized_docs_path = Path(sample_dir)/"tokenized_test.pt"
            tokenized_abstracts = self.get_tokenized_docs(tokenized_docs_path, abstracts, self.tokenizer)
            with open("./docs.json", 'w') as f:
                docs = []
                for i, (abstract, labels_) in enumerate(zip(abstracts, intent_labels)):
                    if i in tokenized_abstracts['id_docs']:
                        doc = {
                            "doc": abstract,
                            "labels": labels_,
                        }
                        docs.append(doc)
                json.dump(docs, f)

            # with open("./true_labels.txt", 'w') as f:
            #     for labels_ in intent_labels:
            #         for label in labels_:
            #             f.write(f"{label}\n")
            #         f.write("\n")

        self.tokenized_abstracts = self.get_tokenized_docs(tokenized_docs_path, abstracts, self.tokenizer)

        self.intent_labels = [
            intent_labels[i]
            for i in self.tokenized_abstracts['id_docs']
        ]

        label_encoder = LabelEncoder()
        label_encoder.fit(list(itertools.chain.from_iterable(all_intent_labels)))
        log.info(f"Labels: {label_encoder.classes_}")
        self.intent_labels = [label_encoder.transform(intent_label) for intent_label in self.intent_labels]

    def filter_(self, data_lst, indices):
        # print(len(data_lst), indices[-1])
        return [data_lst[i] for i in indices]

    @staticmethod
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

    def get_tokenized_docs(self, file_path, docs, tokenizer):
        if file_path.exists():
            tokenized_docs = torch.load(file_path)
        else:
            tokenized_docs = self.tokenize_and_filter(docs, tokenizer)
            torch.save(tokenized_docs, file_path)
        return tokenized_docs

    def read_text_format(self, file_name):
        abstracts_, intent_labels_ = [], []
        # print(f"read text from: {file_name}")
        with open(file_name, errors='ignore') as f:
            for idx, line in enumerate(f):
                if "###" in line:
                    abstract = []
                    intent_labels = []
                if '\t' in line:
                    intent_label, sent = line.split('\t')
                    abstract.append(sent.strip())
                    intent_labels.append(intent_label)
                if line == "\n":
                    abstracts_.append(abstract)
                    intent_labels_.append(intent_labels)
        return {
            "abstracts": abstracts_,
            "intent_labels": intent_labels_,
        }

    @staticmethod
    def prepare_batch_input(sentences_list, tokenizer):
        print("Tokenizing documents")
        # Join each set of sentences with [SEP] and create a batch
        combined_texts = [f" {tokenizer.sep_token} ".join(sentences) for sentences in sentences_list]
        
        # Tokenize the batch of combined texts
        encoded_inputs = tokenizer(
            combined_texts,
            return_tensors="pt",  # PyTorch tensors
            padding=True,         # Pad to the longest sequence in the batch
            truncation=True,      # Truncate sequences to max length
            max_length=512        # Max length for BERT input
        )
        
        return encoded_inputs

    @staticmethod
    def tokenize_and_filter(sentences_list, tokenizer, max_length=512):
        input_ids_list = []
        attention_masks_list = []
        id_docs = []
        
        for i, sentences in enumerate(sentences_list):
            # Join sentences with [SEP] token
            joined_text = ' [SEP] '.join(sentences)
            
            # Tokenize without padding or truncation
            tokenized_output = tokenizer(
                joined_text,
                padding=False,
                truncation=False,
                return_tensors='pt'
            )
            
            # Check the length of the tokenized sequence
            actual_length = tokenized_output['input_ids'].shape[1]
            
            if actual_length <= max_length:
                # Tokenize again with padding and truncation to max_length
                padded_output = tokenizer(
                    joined_text,
                    padding='max_length',
                    truncation=True,
                    max_length=max_length,
                    return_tensors='pt'
                )
                
                input_ids_list.append(padded_output['input_ids'])
                attention_masks_list.append(padded_output['attention_mask'])
                id_docs.append(i)
        
        # Stack all sequences into tensors
        input_ids = torch.cat(input_ids_list, dim=0)
        attention_masks = torch.cat(attention_masks_list, dim=0)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_masks,
            'id_docs': id_docs,
        }

    def __len__(self):
        return len(self.intent_labels)

    def __getitem__(self, idx):
        return (
            self.tokenized_abstracts['input_ids'][idx],
            self.tokenized_abstracts['attention_mask'][idx],
            # torch.tensor(self.theta[idx]),
            torch.tensor(self.intent_labels[idx]),
        )

def custom_collate_fn(batch):
    """
    Custom collate function that returns a tuple of lists.
    
    Args:
        batch (list): A list of tuples, where each tuple contains (input, target).
    
    Returns:
        tuple: A tuple of two lists (inputs, targets).
    """
    input_ids = torch.stack([item[0] for item in batch])
    attention_mask = torch.stack([item[1] for item in batch])
    # thetas = [item[2] for item in batch]
    intent_labels = [item[2] for item in batch]
    return (
        input_ids,
        attention_mask,
        # thetas,
        intent_labels
    )

def val_test_collate_fn(batch):
    input_ids = (torch.stack([item[0][0] for item in batch]), torch.stack([item[0][1] for item in batch]))
    attention_mask = (torch.stack([item[1][0] for item in batch]), torch.stack([item[1][1] for item in batch]))
    thetas = ([item[2][0] for item in batch], [item[2][1] for item in batch])
    intent_labels = ([item[3][0] for item in batch], [item[3][1] for item in batch])
    return input_ids, attention_mask, thetas, intent_labels

class DocDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        seed_sample: int,
        bert_model_name: str,
        batch_size=5, # number of documents in each batch
        n_classes=5,
    ):
        super().__init__()
        ic("Creating DocDataModule")
        self.batch_size = batch_size
        self.data_dir = data_dir
        self.seed_sample = seed_sample
        self.bert_model_name = bert_model_name
        # self.num_workers = 1
    
    def setup(self, stage: Optional[str] = None):
        self.train_data = DocDataset(
            data_dir = self.data_dir,
            seed_sample=self.seed_sample,
            bert_model_name=self.bert_model_name,
            mode='fit'
        )

        self.val_data = DocDataset(
            data_dir = self.data_dir,
            seed_sample=self.seed_sample,
            bert_model_name=self.bert_model_name,
            mode='val'
        )

        self.test_data = DocDataset(
            data_dir = self.data_dir,
            seed_sample=self.seed_sample,
            bert_model_name=self.bert_model_name,
            mode='test'
        )

        log.info(f"Train size: {len(self.train_data)}")
        log.info(f"Validation size: {len(self.val_data)}")
        log.info(f"Test size: {len(self.test_data)}")

    def train_dataloader(self):
        return DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=custom_collate_fn,
            # num_workers=self.num_workers
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_data,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=custom_collate_fn,
            # collate_fn=val_test_collate_fn,
            # num_workers=self.num_workers
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_data,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=custom_collate_fn,
            # num_workers=self.num_workers
        )
    
    def predict_dataloader(self):
        return DataLoader(
            self.test_data,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=custom_collate_fn,
            # num_workers=self.num_workers
        )


if __name__ == '__main__':
    dm = DocDataModule(
        doc_path="./data/preprocessed/chemical_train_test_valid",
        data_dir="./data/preprocessed/chemical_train_test_valid",
        bert_model_name="allenai/scibert_scivocab_uncased",
        batch_size=3,
    )
    dm.setup('fit')
    print(len(dm.train_data))
    print(len(dm.val_data))
    print(len(dm.test_data))
    dataloader = dm.val_dataloader()
    batch = next(iter(dataloader))
    print(f"{batch[0][0].shape}")
    print(f"{batch[0][1].shape}")
    print(f"{batch[2][0]}")
    print(f"{batch[2][1]}")