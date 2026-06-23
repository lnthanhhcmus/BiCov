class MSVD(object):
    vid_type = 'avi'
    rel_type = 'complex'
    raw_path = "./data/MSVD/raw_videos"
    list_path = "./data/MSVD/{}_list.txt"
    triplet_path = "./data/MSVD/triplets.json"
    split_triplet_path = "./data/MSVD/complex/{}.txt"
    caption_path = "./data/MSVD/MSVD.json"
    feature_paths = {
        "visual": "./data/MSVD/features/MSVD_visual_{}.h5",
        "motion": "./data/MSVD/features/MSVD_motion_{}.h5",
        "relation": "./data/MSVD/features/MSVD_complex_{}.h5",
        "text": "./data/MSVD/features/MSVD_text_{}.h5"
    }

class MSRVTT(object):
    vid_type = 'mp4'
    rel_type = 'complex'
    raw_path = "./data/MSRVTT/raw_videos"
    list_path = "./data/MSRVTT/{}_list_full.txt"
    triplet_path = "./data/MSRVTT/triplets.json"
    split_triplet_path = "./data/MSRVTT/complex/{}.txt"
    caption_path = "./data/MSRVTT/MSRVTT.json"
    feature_paths = {
        "visual": "./data/MSRVTT/features/MSRVTT_visual_{}.h5",
        "motion": "./data/MSRVTT/features/MSRVTT_motion_{}.h5",
        "relation": "./data/MSRVTT/features/MSRVTT_complex_{}.h5",
        "text": "./data/MSRVTT/features/MSRVTT_text_{}.h5"
    }

class Config(object):
    def __init__(self, dataset='MSVD'):
        self.dataset = dataset
        self.loader = {
            'MSVD': MSVD,
            'MSRVTT': MSRVTT
        }[self.dataset]
        self.batch_size = 32
        self.epoch = {
            'MSVD': 25,
            'MSRVTT': 15
        }[self.dataset]
        self.max_length = 30
        self.d_visual = 256
        self.d_motion = 1024
        self.d_relation = 300
        self.d_feat = [self.d_visual, self.d_motion, self.d_relation]
        self.d_model = 512
        self.d_hidden = 2048
        self.num_head = 8
        self.n_heads_big = 128
        self.num_layers = 4
        self.dropout = 0.1
        self.weight_decay = 0.5e-5
        self.lr_decay_start_from = 12
        self.lr_decay_gamma = 0.5
        self.lr_decay_patience = 5
        self.smoothing = 0.15
        self.reg_lambda = 0.6
        self.gradient_clip = 5.0
        self.lr = 1e-4
        self.beam_size = 3
