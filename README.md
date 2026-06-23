# BiCoV: Bidirectional Video Captioning via ComplEx-Enhanced Knowledge Graph Reasoning

This repository provides the official implementation of **BiCoV**, proposed in the manuscript:

**“BiCoV: Bidirectional Video Captioning via ComplEx-Enhanced Knowledge Graph Reasoning”**

The manuscript is currently **under review**.

BiCoV is a knowledge-enhanced video captioning framework that integrates multimodal visual representations, ComplEx-based knowledge graph embeddings, and bidirectional transformer decoding. The model uses BLIP-2 to extract semantically rich appearance features, I3D to capture motion information, and a caption-driven knowledge graph construction strategy to model semantic relationships among visual entities.

## Environment Setup

Create and activate the Conda environment:

```bash
conda env create -f env.yml
conda activate bicov
```

## Data Directory Structure

Please organize the dataset and extracted features using the following structure:

```text
data/
└── dataset/
    ├── raw_videos/
    ├── features/
    ├── complex/
    ├── dataset.json
    ├── train_list.txt
    ├── val_list.txt
    └── test_list.txt
```

where:

* `raw_videos/` contains the original video files.
* `features/` stores the extracted visual and motion features.
* `complex/` stores ComplEx-based knowledge graph embeddings.
* `dataset.json` contains video-caption annotations and metadata.
* `train_list.txt`, `val_list.txt`, and `test_list.txt` define the training, validation, and test splits.

## Feature Extraction

To extract visual and motion features from videos, run:

```bash
python feature_extract.py
```

## Model Training

To train the BiCoV model, run:

```bash
python train.py
```

## Datasets

The experiments are conducted on two widely used video captioning benchmarks: **MSR-VTT** and **MSVD**.

* MSR-VTT: https://cove.thecvf.com/datasets/839
* MSVD: https://1drv.ms/f/c/9885907f04ed65f9/Et9Y3tuq975IpPlTQfxSt8QB9-_SidSSZvb4VacpnpYPkg?e=FlMhlm

## Citation

The manuscript is currently under review. Citation information will be updated after publication.

```bibtex
@article{bicov2026,
  title   = {BiCoV: Bidirectional Video Captioning via ComplEx-Enhanced Knowledge Graph Reasoning},
  author  = {Author information will be updated after review},
  journal = {Under review},
  year    = {2026}
}
```

## Notes

This repository is released for research purposes. Additional instructions, pretrained features, and trained model checkpoints will be updated progressively.
