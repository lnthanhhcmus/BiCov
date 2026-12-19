# Data files

Small files are in this repository. The feature files are too large for GitHub and are hosted separately.

**Download location of the large files: https://drive.google.com/drive/folders/1MwttDl3HqgRD8eBiSw4RBbmSI_Nesjtk?usp=sharing**

Place every feature file in `data/<DATASET>/features/`.

## In this repository

| File | Content |
|---|---|
| `data/MSVD/graph/triples.json`, `data/MSRVTT/graph/triples.json` | Knowledge graph in indexed form: `{split: {video: [[head, relation, tail], ...]}}` with integer ids |
| `data/<DATASET>/graph/stats.json` | Graph statistics (videos, distinct triples, entities, relations, triples per video) |
| `data/<DATASET>/graph/embed_*.json` | Settings and link-prediction scores of each trained embedding |
| `data/<DATASET>/*_list*.txt`, caption `.json` | Splits and reference captions |

## Hosted separately

| File pattern | Content | Size |
|---|---|---|
| `MSVD_visual_{train,val,test}.h5` | BLIP-2 appearance features, 30 frames, 256-d | 61 MB |
| `MSVD_motion_{train,val,test}.h5` | I3D motion features, 1024-d | 243 MB |
| `MSVD_text_{train,val,test}.h5` | BLIP-2 frame captions | 6 MB |
| `MSVD_cxn3_{train,val,test}.h5` | ComplEx-N3 relational features (final model) | 56 MB |
| `MSVD_cxn3ind_{train,val,test}.h5` | ComplEx-N3, inductive variant | 50 MB |
| `MSVD_complex_{train,val,test}.h5` | ComplEx relational features of the first submission | 57 MB |
| `MSVD_relation_{train,val,test}.h5` | TransE relational features of the first submission | 15 MB |
| `MSVD_transen3_*`, `MSVD_distmultn3_*` | TransE-N3 and DistMult-N3 relational features | 28 MB each |
| `MSVD_irv2_{train,val,test}.h5` | Inception-ResNet-V2 appearance features | 364 MB |
| `MSRVTT_visual_*`, `MSRVTT_motion_*`, `MSRVTT_text_*` | BLIP-2, I3D and frame captions of MSR-VTT | see shared folder |
| `MSRVTT_cxn3_{train,val,test}.h5` | ComplEx-N3 relational features (final model) | 324 MB |
| `MSRVTT_complex_*`, `MSRVTT_relation_*` | Relational features of the first submission | see shared folder |

Each `.h5` file has one dataset per video id. Relational features are `[K, 300]` arrays, one row per triple, given as the modulus of the concatenated ComplEx embeddings of head, relation and tail.
