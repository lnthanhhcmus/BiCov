import json
import h5py
import time
import torch
import random
from tqdm import tqdm
from collections import defaultdict
from torch.utils.data import DataLoader
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from loader import Transform, FeatTransform, Vocabulary, MyDataset

def read_video_list(txt_file):
    with open(txt_file, "r") as f:
        return set(line.strip() for line in f.readlines())

def load_caption(vid_list, caption_path):
    captions = []
    with open(caption_path, "r", encoding="utf-8") as f:
        caption_file = json.load(f)
    for ann in caption_file["annotations"]:
        if ann["image_id"] in vid_list:
            captions.append(ann["caption"])
    return captions

def load_caption_list(vid_list, caption_path):
    captions = []
    l2r_captions = defaultdict(list)
    r2l_captions = defaultdict(list)
    with open(caption_path, "r", encoding="utf-8") as f:
        caption_file = json.load(f)
    for ann in caption_file["annotations"]:
        if ann["image_id"] in vid_list:
            vid_id = ann["image_id"]
            caption = ann["caption"]
            l2r_captions[vid_id].append(caption)
            r2l_captions[vid_id].append(' '.join(reversed(caption.split())))
    for vid_id in r2l_captions:
        random.shuffle(r2l_captions[vid_id])
    for vid_id in l2r_captions:
        if vid_id in l2r_captions and vid_id in r2l_captions:
            for l2r, r2l in zip(l2r_captions[vid_id], r2l_captions[vid_id]):
                captions.append((vid_id, l2r, r2l))
    return captions

def load_pseudo_caption(caption_path):
    captions = []
    with h5py.File(caption_path, "r") as f:
        for key in f.keys():
            data = f[key][:]
            data_str = [s.decode("utf-8") if isinstance(s, bytes) else s for s in data.flatten()]
            captions += list(set(data_str))
    return captions

def load_feat(feat_path):
    with h5py.File(feat_path, "r") as f:
        feat = {key: f[key][:] for key in f.keys()}
        return feat

def parse_batch(batch, device='cuda'):
    vid_id, visual, motion, relation, l2r_caption, r2l_caption = batch
    visual_feats = visual.to(device, dtype=torch.float)
    motion_feats = motion.to(device, dtype=torch.float)
    relation_feats = relation.to(device, dtype=torch.float)
    feats = (visual_feats, motion_feats, relation_feats)
    l2r_caption = l2r_caption.long().cuda()
    r2l_caption = r2l_caption.long().cuda()
    return vid_id, feats, l2r_caption, r2l_caption

def calc_scores(ref, hypo):
    scorers = [
        (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
        (Cider(), "CIDEr")
    ]
    final_scores = {}
    for scorer, method in scorers:
        score, scores = scorer.compute_score(ref, hypo)
        if type(score) == list:
            for m, s in zip(method, score):
                final_scores[m] = s
        else:
            final_scores[method] = score
    return final_scores

def load_data(Dataset, Config):
    total_vid_list = set()
    captions = load_caption(total_vid_list, Dataset.caption_path)
    vid_list = {}
    caption_lists = {}
    features = {}
    for split in ["train", "val", "test"]:
        vid_list[split] = read_video_list(Dataset.list_path.format(split))
        total_vid_list.update(vid_list[split])
        caption_lists[split] = load_caption_list(vid_list[split], Dataset.caption_path)
        features[split] = {
            "visual": load_feat(Dataset.feature_paths["visual"].format(split)),
            "motion": load_feat(Dataset.feature_paths["motion"].format(split)),
            "relation": load_feat(Dataset.feature_paths["relation"].format(split))
        }

        pseudo_caption_path = Dataset.feature_paths["text"].format(split)
        captions += load_pseudo_caption(pseudo_caption_path)

    caption_transform = Transform()
    feat_transform = FeatTransform(Config.max_length)
    vocab = Vocabulary(captions, caption_transform, Config.max_length)

    dataloaders = {}
    for split in ["train", "val", "test"]:
        dataset = MyDataset(features[split]["visual"], features[split]["motion"], features[split]["relation"], caption_lists[split], vocab, feat_transform, Config.d_feat)
        dataloaders[split] = DataLoader(dataset, batch_size=Config.batch_size, shuffle=(split == "train"))
    return dataloaders["train"], dataloaders["val"], dataloaders["test"], vocab

def idxs_to_sentence(idxs, idx2word, pad_id, end_id):
    words = []
    for idx in idxs[1:]:
        idx = idx.item()
        if idx == pad_id:
            continue
        if idx == end_id:
            break
        word = idx2word[idx]
        words.append(word)
    sentence = ' '.join(words)
    return sentence

def get_predicted_captions(data_loader, model, beam_size, max_length):
    def build_onlyonce_iter(data_loader):
        onlyonce_dataset = {}
        tqdm(iter(data_loader)).set_description('build onlyonce_iter:')
        for batch in tqdm(iter(data_loader)):
            vids, feats, _, _ = parse_batch(batch)
            for vid, image_feat, motion_feat, rel_feat in zip(vids, feats[0], feats[1], feats[2]):
                if vid not in onlyonce_dataset:
                    onlyonce_dataset[vid] = (image_feat, motion_feat, rel_feat)
        onlyonce_iter = []
        vids = list(onlyonce_dataset.keys())
        feats = list(onlyonce_dataset.values())
        del onlyonce_dataset
        torch.cuda.empty_cache()
        time.sleep(5)
        batch_size = 1
        while len(vids) > 0:
            image_feats = []
            motion_feats = []
            rel_feats = []
            for image_feature, motion_feature, rel_feat in feats[:batch_size]:
                image_feats.append(image_feature)
                motion_feats.append(motion_feature)
                rel_feats.append(rel_feat)
            onlyonce_iter.append((vids[:batch_size],
                                    (torch.stack(image_feats), torch.stack(motion_feats), torch.stack(rel_feats))))
            vids = vids[batch_size:]
            feats = feats[batch_size:]
        return onlyonce_iter

    model.eval()

    onlyonce_iter = build_onlyonce_iter(data_loader)

    l2r_vid2pred = {}

    with torch.no_grad():
        for vids, feats in tqdm(onlyonce_iter):
            r2l_captions, l2r_captions = model.beam_search_decode(feats, beam_size, max_length)
            l2r_captions = [" ".join(caption[0].value) for caption in l2r_captions]
            l2r_vid2pred.update({v: p for v, p in zip(vids, l2r_captions)})
    return l2r_vid2pred


def get_groundtruth_captions(data_loder, vocab):
    r2l_vid2GTs = {}
    l2r_vid2GTs = {}
    pad_id = vocab.word2idx["<PAD>"]
    end_id = vocab.word2idx["<EOS>"]
    for batch in tqdm(iter(data_loder)):

        vids, _, l2r_captions, r2l_captions = parse_batch(batch)

        for vid, l2r_caption in zip(vids, l2r_captions):
            if vid not in l2r_vid2GTs:
                l2r_vid2GTs[vid] = []
            l2r_caption = idxs_to_sentence(l2r_caption, vocab.idx2word, pad_id, end_id)
            l2r_vid2GTs[vid].append(l2r_caption)
    return l2r_vid2GTs

def score(vid2pred, vid2GTs):
    assert set(vid2pred.keys()) == set(vid2GTs.keys())
    vid2idx = {v: i for i, v in enumerate(vid2pred.keys())}
    refs = {vid2idx[vid]: GTs for vid, GTs in vid2GTs.items()}
    hypos = {vid2idx[vid]: [pred] for vid, pred in vid2pred.items()}

    scores = calc_scores(refs, hypos)
    return scores