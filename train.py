from utils import load_data, parse_batch, get_predicted_captions, get_groundtruth_captions, score
from config import Config
import json
from tqdm import tqdm
import torch
from models.abd_transformer import pad_mask, ABDTransformer
from models.label_smoothing import LabelSmoothing

def train(e, model, optimizer, train_dataloader, vocab, smoothing, reg_lambda, gradient_clip):
    model.train()
    pad_idx = vocab.word2idx['<PAD>']
    criterion = LabelSmoothing(len(vocab), pad_idx, smoothing)
    t = tqdm(train_dataloader, desc=f"Epoch {e+1}")
    total_loss = []
    for batch in t:
        _, feats, l2r_captions, r2l_captions = parse_batch(batch)

        r2l_trg = r2l_captions[:, :-1]
        r2l_trg_y = r2l_captions[:, 1:]
        r2l_norm = (r2l_trg_y != pad_idx).data.sum()
        l2r_trg = l2r_captions[:, :-1]
        l2r_trg_y = l2r_captions[:, 1:]
        l2r_norm = (l2r_trg_y != pad_idx).data.sum()

        mask = pad_mask(feats, r2l_trg, l2r_trg, pad_idx)

        optimizer.zero_grad()
        r2l_pred, l2r_pred = model(feats, r2l_trg, l2r_trg, mask)

        r2l_loss = criterion(r2l_pred.view(-1, len(vocab)),
                            r2l_trg_y.contiguous().view(-1)) / r2l_norm
        l2r_loss = criterion(l2r_pred.view(-1, len(vocab)),
                            l2r_trg_y.contiguous().view(-1)) / l2r_norm

        loss = reg_lambda * l2r_loss + (1 - reg_lambda) * r2l_loss
        t.set_postfix(loss=loss.item())
        loss.backward()
        if gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()

        total_loss.append(loss.item())

    return sum(total_loss) / len(total_loss)

def validate(e, model, val_dataloader, vocab, smoothing, reg_lambda):
    model.eval()
    pad_idx = vocab.word2idx['<PAD>']
    criterion = LabelSmoothing(len(vocab), pad_idx, smoothing)
    total_loss = []
    with torch.no_grad():
        t = tqdm(val_dataloader, desc=f"Validation {e+1}")
        for batch in t:
            _, feats, l2r_captions, r2l_captions = parse_batch(batch)

            r2l_trg = r2l_captions[:, :-1]
            r2l_trg_y = r2l_captions[:, 1:]
            r2l_norm = (r2l_trg_y != pad_idx).data.sum()
            l2r_trg = l2r_captions[:, :-1]
            l2r_trg_y = l2r_captions[:, 1:]
            l2r_norm = (l2r_trg_y != pad_idx).data.sum()

            mask = pad_mask(feats, r2l_trg, l2r_trg, pad_idx)

            r2l_pred, l2r_pred = model(feats, r2l_trg, l2r_trg, mask)

            r2l_loss = criterion(r2l_pred.view(-1, len(vocab)),
                                    r2l_trg_y.contiguous().view(-1)) / r2l_norm
            l2r_loss = criterion(l2r_pred.view(-1, len(vocab)),
                                    l2r_trg_y.contiguous().view(-1)) / l2r_norm

            loss = reg_lambda * l2r_loss + (1 - reg_lambda) * r2l_loss
            t.set_postfix(loss=loss.item())

            total_loss.append(loss.item())

    return sum(total_loss) / len(total_loss)

def evaluate(data_loader, model, vocab, beam_size, max_length):
    l2r_vid2pred = get_predicted_captions(data_loader, model, beam_size, max_length)
    l2r_vid2GTs = get_groundtruth_captions(data_loader, vocab)
    l2r_scores = score(l2r_vid2pred, l2r_vid2GTs)
    return l2r_vid2GTs, l2r_vid2pred, l2r_scores

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = Config(dataset='MSVD')
    Loader = config.loader
    train_dataloader, val_dataloader, test_dataloader, vocab = load_data(Loader, config)
    model = ABDTransformer(vocab, config.d_feat, config.d_model, config.d_hidden, config.num_head, config.num_layers, config.dropout, 'three', device, config.n_heads_big)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay, amsgrad=True)

    path_name = "msvd_log"
    log_path = f"./logs/{path_name}.txt"

    with open(log_path, "w") as f:
        f.write("Epoch\tTrain Loss\tVal Loss\n")

    for e in range(config.epoch):
        train_loss = train(e, model, optimizer, train_dataloader, vocab, config.smoothing, config.reg_lambda, config.gradient_clip)
        val_loss = validate(e, model, val_dataloader, vocab, config.smoothing, config.reg_lambda)

        with open(log_path, "a") as f:
            f.write(f"{e+1}\t{train_loss:.4f}\t{val_loss:.4f}\n")

    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
    }, f"./checkpoint/{path_name}.pth")

    refs, hypos, scores = evaluate(test_dataloader, model, vocab, config.beam_size, config.max_length)

    with open(log_path, "a") as f:
        f.write("\nValidation Scores:\n")
        for metric, score in scores.items():
            f.write(f"{metric}: {float(score)}\n")

    with open("./result/msvd_pred.json", "w", encoding="utf-8") as f:
        json.dump(hypos, f, ensure_ascii=False, indent=4)