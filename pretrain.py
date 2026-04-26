import logging
import os
import time

import torch
import torch.nn as nn

from dataLoader import load_social_graph, pretrain_dataloaders
from model import MILD
from utils.Metric import Metrics
from utils.Optim import build_optimizer
from utils.config import parse_args, save_json, setup


def inference(args, model, dataloader, graph, user_embedding):
    model.eval()
    scores = {f"hit@{k}": 0.0 for k in args.metric_k}
    scores.update({f"map@{k}": 0.0 for k in args.metric_k})
    n_total_words = 0

    with torch.no_grad():
        for batch in dataloader:
            prediction, label = model(args, batch, graph, user_embedding)
            scores_batch, scores_len = Metrics(args).compute_metric(prediction, label.contiguous().view(-1))
            n_total_words += scores_len
            for key, value in scores_batch.items():
                scores[key] += value * scores_len

    if n_total_words == 0:
        return scores

    for key in scores:
        scores[key] /= n_total_words
    return scores


def train(args):
    global best_scores
    # During pretraining, disable bias attention so the model learns basic user
    # representations first.  Fine-tuning (main.py) will re-enable it.
    original_biasAttn = args.biasAttn
    args.biasAttn = False
    train_dataloader, val_dataloader, test_dataloader = pretrain_dataloaders(args)
    graph = load_social_graph(args)
    if graph is not None:
        graph = graph.to(torch.device(args.device))

    model = MILD(args).to(torch.device(args.device))
    user_embedding = None

    num_total_steps = max(1, len(train_dataloader) * args.max_epochs)
    optimizer, scheduler = build_optimizer(args, model, num_total_steps)
    loss_function = nn.CrossEntropyLoss(ignore_index=0)

    step = 0
    best_score = args.best_score
    best_scores = {}
    no_improve_count = 0
    checkpoint_path = os.path.join(args.saved_model_path, f"{args.dataset}.bin")
    start_time = time.time()

    for epoch in range(args.max_epochs):
        print(f"\n[ Pretraining Epoch {epoch} ]")
        for batch in train_dataloader:
            model.train()
            pred_user, label = model(args, batch, graph, user_embedding)
            loss = loss_function(pred_user, label)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

            step += 1
            if step % args.print_steps == 0:
                time_per_step = (time.time() - start_time) / max(1, step)
                remaining_time = time_per_step * (num_total_steps - step)
                remaining_time = time.strftime("%H:%M:%S", time.gmtime(remaining_time))
                logging.info("Epoch %s step %s eta %s: loss %.3f", epoch, step, remaining_time, loss.item())

        val_scores = inference(args, model, val_dataloader, graph, user_embedding)
        print(" # ----------Validation Result---------")
        for metric, value in val_scores.items():
            print(f" {metric} {value}")

        current_score = sum(val_scores.values())
        if current_score > best_score:
            best_score = current_score
            best_scores = val_scores
            no_improve_count = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "metrics": val_scores}, checkpoint_path)
            print(" --> Save Model <-- ")
        else:
            no_improve_count += 1
            print(f" No improvement for {no_improve_count} epochs")
            if no_improve_count >= args.early_stop_patience:
                print(" Early stopping triggered")
                break

    test_scores = inference(args, model, test_dataloader, graph, user_embedding)
    print("\n #-------Pretrain Test Result-------")
    for metric, value in test_scores.items():
        print(f" {metric} {value}")

    # Restore original biasAttn setting
    args.biasAttn = original_biasAttn

    if args.save_results:
        save_json({
            "bias_mode": args.bias_mode,
            "pretrain_source": args.pretrain_source,
            "validation_best": best_scores,
            "test": test_scores,
        }, args.prediction_metrics_path)


def main():
    args = parse_args()
    setup(args)
    os.makedirs(args.saved_model_path, exist_ok=True)
    logging.info("Training/Testing parameters: %s", args)
    train(args)


if __name__ == "__main__":
    main()
