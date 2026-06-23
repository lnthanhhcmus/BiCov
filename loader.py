import re
import numpy as np
from collections import Counter
import torch
from torch.utils.data import Dataset

class Transform(object):
    def __call__(self, caption):
        caption = caption.encode('ascii', 'ignore').decode('ascii')
        caption = caption.lower()
        caption = re.sub(r'[^\w\s]', '', caption)
        return caption.split()

class Vocabulary(object):
    def __init__(self, captions, transform, max_length):
        self.captions = captions
        self.transform = transform
        self.max_length = max_length
        self.word2idx = {}
        self.idx2word = {}
        self.build()

    def build(self):
        tokens = []
        for caption in self.captions:
            tokens += self.transform(caption)

        word_freq = Counter(tokens)
        sorted_words = [w for w, _ in word_freq.most_common()]

        special_tokens = ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]
        vocab_list = special_tokens + sorted_words

        self.word2idx = {token: idx for idx, token in enumerate(vocab_list)}
        self.idx2word = {idx: token for token, idx in self.word2idx.items()}

    def __len__(self):
        return len(self.word2idx)

    def __call__(self, caption):
        tokens = self.transform(caption)
        tokens = ["<SOS>"] + tokens
        caption = [self.word2idx[token] if token in self.word2idx else self.word2idx["<UNK>"] for token in tokens]
        if len(caption) > self.max_length - 1:
            caption = caption[:self.max_length - 1]
            caption += [self.word2idx["<EOS>"]]
        else:
            caption += [self.word2idx["<EOS>"]]
            if len(caption) < self.max_length:
                caption += [self.word2idx["<PAD>"]] * (self.max_length - len(caption))
        return torch.tensor(caption)

class FeatTransform(object):
    def __init__(self, max_length):
        self.max_length = max_length

    def padding(self, data, data_len, data_dim):
        if data_len == 0:
            return np.zeros((self.max_length, data_dim), dtype=data.dtype)
        num_padding = self.max_length - data_len
        padding_array =  np.zeros((num_padding, data_dim), dtype=data.dtype)
        return np.concatenate([data, padding_array], axis=0)

    def sample(self, data, data_len):
        sample_idx = np.linspace(0, data_len-1, self.max_length, dtype=int)
        return np.array([data[i] for i in sample_idx])

    def __call__(self, data, data_dim):
        if len(data) < self.max_length:
            data = self.padding(data, len(data), data_dim)
        elif len(data) > self.max_length:
            data = self.sample(data, len(data))
        return torch.tensor(data)

class MyDataset(Dataset):
    def __init__(self, visual_feat, motion_feat, relation_feat, caption_list, caption_transform, feat_transform, feat_dim):
        self.visual_feat = visual_feat
        self.motion_feat = motion_feat
        self.relation_feat = relation_feat
        self.caption_list = caption_list
        self.caption_transform = caption_transform
        self.feat_transform = feat_transform
        self.feat_dim = feat_dim

    def __len__(self):
        return len(self.caption_list)

    def __getitem__(self, idx):
        vid_id, l2r_caption, r2l_caption = self.caption_list[idx]
        visual_feat = self.feat_transform(self.visual_feat[vid_id], self.feat_dim[0])
        motion_feat = self.feat_transform(self.motion_feat[vid_id], self.feat_dim[1])
        relation_feat = self.feat_transform(np.abs(self.relation_feat[vid_id]), self.feat_dim[2])

        l2r_caption = self.caption_transform(l2r_caption)
        r2l_caption = self.caption_transform(r2l_caption)

        return vid_id, visual_feat, motion_feat, relation_feat, l2r_caption, r2l_caption