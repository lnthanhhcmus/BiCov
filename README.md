# BiCoV: Bidirectional Video Captioning via ComplEx-Enhanced Knowledge Graph Reasoning

Official code and data of BiCoV. The manuscript is under review at *Knowledge-Based Systems* (revised version, December 2026).

BiCoV reads a video-specific knowledge graph from vision-language captions of the sampled frames, embeds its triples with ComplEx, and fuses the relational features with BLIP-2 appearance and I3D motion features in the forward pathway of a bidirectional transformer captioner.

## Results of the revised paper

Standard coco-caption protocol (original references, PTB tokenizer), mean over five seeds, checkpoint selected by validation CIDEr.

| Dataset | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---|---|---|---|
| MSVD | 64.6 | 42.2 | 79.9 | 124.4 ± 1.8 |
| MSR-VTT | 46.8 | 30.4 | 64.4 | 59.5 ± 1.1 |

Every run of the paper is listed in `results/runs.csv`, and every paired bootstrap test in `results/paired_bootstrap.csv`. The ratings of the human evaluation of captions (three annotators, 93 MSVD videos) and of the manual check of triples (two annotators, 100 triples) are in `results/human_studies/`, with the script that computes the figures reported in the paper.

**Note on evaluation.** The code at the root of this repository (`train.py`, `utils.py`) is the code of the first submission. Its evaluation maps the reference captions through the model vocabulary before scoring, which raises all metrics, and its vocabulary is built from frame captions. The scores it prints are therefore not comparable with the literature. All results of the revised paper come from `bicov_r1/`, which uses the standard protocol and can also report the earlier one (`--vocab legacy --pe legacy`).

## Repository layout

| Path | Content |
|---|---|
| `bicov_r1/` | Code of the revised paper: captioner training and evaluation (`run.py`), knowledge graph tools (`kg_tools.py`), ComplEx-N3 embedding (`kge_n3.py`), job lists of all experiments (`jobs/`), statistics (`stats_tools.py`) |
| `data/<DATASET>/graph/` | Knowledge graphs in indexed form (`triples.json`), graph statistics, and the settings and link-prediction scores of the trained embeddings (`embed_*.json`) |
| `data/<DATASET>/features/` | Feature files, see `DATA.md` for the list and the download location of the large files |
| `prompts/` | Prompt used for triple extraction |
| `triple_eval/` | Triples extracted again for 35 test videos, with the script, the automatic statistics and the labels of the model judge |
| `results/` | Scores of all runs, paired bootstrap tests, error analysis, training cost, and the item-level ratings of the two human studies in `results/human_studies/` |
| `figures/` | Script and data of the loss figure |
| `feature_extract.py`, `i3d/` | Offline stage of the first submission: frame sampling, BLIP-2 features and captions, triple extraction, I3D features |
| `train.py`, `config.py`, `loader.py`, `utils.py`, `models/`, `pycocoevalcap/` | Captioner of the first submission, kept for reference |

## Requirements

```bash
pip install -r bicov_r1/requirements.txt
```

Java is needed for the PTB tokenizer and METEOR. A single GPU with 8 GB of memory is enough for the captioner.

## Reproducing the final model

`DATA` is the folder that holds `MSVD/` and `MSRVTT/` (see `DATA.md`).

```bash
DATA=data

# 1. Knowledge graph in indexed form. Already provided in data/<DATASET>/graph/triples.json.
#    It can be recovered again from the stored relational features:
python bicov_r1/kg_tools.py recover --data $DATA --dataset MSVD

# 2. ComplEx-N3 embedding of the graph. Writes data/MSVD/features/MSVD_cxn3_{train,val,test}.h5.
#    The files used in the paper can also be downloaded (DATA.md).
python bicov_r1/kge_n3.py --data $DATA --dataset MSVD --reg 0.003 --kind cxn3

# 3. Captioner, five seeds
for S in 1 2 3 4 5; do
  python bicov_r1/run.py --data $DATA --dataset MSVD --seed $S --rel cxn3 --tag msvd_cxn3_s$S --out runs
done

# 4. Table of all runs and a paired bootstrap test between two configurations
python bicov_r1/stats_tools.py collect --out runs
python bicov_r1/stats_tools.py compare --out runs --a msvd_cxn3 --b msvd_nokg
```

Replace `MSVD` by `MSRVTT` for the second dataset. Each run writes `metrics.json` (scores under both protocols, loss per epoch, parameters, time, memory), `preds_test.json` and `cider_per_video.json` into `runs/<tag>/`.

### Other experiments

The files in `bicov_r1/jobs/` list every run of the paper as `tag | arguments`. `run_queue.py` executes a list and skips finished runs:

```bash
python bicov_r1/run_queue.py --jobs bicov_r1/jobs/19_msvd_final.txt --data $DATA --out runs --workers 2
```

Main switches of `run.py`:

| Argument | Meaning |
|---|---|
| `--rel none` | no knowledge graph |
| `--rel complex`, `--rel relation` | ComplEx and TransE embeddings of the first submission |
| `--rel cxn3ind` | ComplEx-N3 trained on the triples of the training videos only (`kge_n3.py --mode inductive --kind cxn3ind`) |
| `--vis irv2` | Inception-ResNet-V2 appearance features in place of BLIP-2 |
| `--decoder fwd` | forward decoder only |
| `--rel_backward` | relational features also in the backward pathway |
| `--fusion meanpool`, `--fusion concat` | alternatives to position-wise addition |
| `--rel_ft` | joint fine-tuning of the embeddings |
| `--c2r real`, `realimag`, `absphase` | alternatives to the modulus |
| `--lam`, `--max_triples`, `--frames`, `--smoothing`, `--beam` | sensitivity analysis |
| `--extra_noise 10,30,50,100`, `--extra_shuffle N` | decoding with replaced or shuffled triples |

## Knowledge acquisition

`feature_extract.py` is the offline stage: 30 frames per video are sampled, BLIP-2 (Flan-T5-XXL) produces one caption per frame, and a language model turns the distinct captions of a video into at most 30 triples with the prompt in `prompts/triple_extraction_prompt.txt`. The script needs your own API key and database settings, which are left empty in this repository.

Two facts limit exact reproduction of this stage. The text of the triples was not stored when the graphs were built, so the graphs are released in indexed form, which is sufficient to reproduce every captioning result. The Gemini Flash versions used at that time (2.0 and 2.5) are no longer served. `triple_eval/` therefore contains triples extracted again with the same prompt and gemini-3.6-flash for 35 test videos (`extract_sample.py`, `triples_sample.json`), together with the quality analysis reported in the paper.

## Datasets

* MSR-VTT: https://cove.thecvf.com/datasets/839
* MSVD: https://1drv.ms/f/c/9885907f04ed65f9/Et9Y3tuq975IpPlTQfxSt8QB9-_SidSSZvb4VacpnpYPkg?e=FlMhlm

## Citation

The manuscript is under review. Citation information will be updated after publication.

```bibtex
@article{bicov2026,
  title   = {Bidirectional Video Captioning via ComplEx-Enhanced Knowledge Graph Reasoning},
  author  = {Le, Thanh and Nguyen, Hanh Hong and Huynh, Ngoc Doan-Minh},
  journal = {Under review},
  year    = {2026}
}
```
