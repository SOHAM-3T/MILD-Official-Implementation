import os
import time
import logging
import torch
import torch.nn as nn
from utils.Optim import build_optimizer
from utils.Metric import Metrics
from dataLoader import load_social_graph, tuning_dataloaders
from utils.config import parse_args, setup
from model import MILD


def train(args):
    # 1. Load data
    global best_scores
    tune_dataloader, test_dataloader = tuning_dataloaders(args)
    graph = load_social_graph(args).cuda()
    user_embedding = None

    # 2. Build model and optimizers
    model = MILD(args)
    model = model.to(args.device)

    # Load pre-trained model checkpoint
    checkpoint_path = f'checkpoint/{args.dataset}.bin'
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f'Loaded pre-trained model from {checkpoint_path}')
    else:
        print(f'No pre-trained model found at {checkpoint_path}, starting from scratch')

    t_scores = inference(args, model, test_dataloader, graph, user_embedding)
    print(' # ----------Pretrain Result---------')
    for metric in t_scores.keys():
        print(' ' + metric + ' ' + str(t_scores[metric]))

    num_total_steps = len(tune_dataloader) * args.max_epochs
    optimizer, scheduler = build_optimizer(args, model, num_total_steps)
    loss_function = nn.CrossEntropyLoss(ignore_index=0)


    # 3. Training
    step = 0
    best_score = args.best_score
    start_time = time.time()

    for epoch in range(args.max_epochs):
        print('\n[ Training Epoch ', epoch, ']')
        for batch in tune_dataloader:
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
                remaining_time = time.strftime('%H:%M:%S', time.gmtime(remaining_time))
                logging.info(f"Epoch {epoch} step {step} eta {remaining_time}: loss {loss:.3f}")

        t_scores = inference(args, model, test_dataloader, graph, user_embedding)
        print(' # ----------Test Result---------')
        for metric in t_scores.keys():
            print(' ' + metric + ' ' + str(t_scores[metric]))

        current_score = sum(t_scores.values())
        if current_score > best_score:
            best_score = current_score
            best_scores = t_scores

            no_improve_count = 0
        else:
            no_improve_count += 1
            print(f' No improvement for {no_improve_count} epochs')
            if no_improve_count >= 3:
                print(' Early stopping triggered')
                break

    print('\n #-------Reported Result-------')
    for metric in best_scores.keys():
        print(' ' + metric + ' ' + str(best_scores[metric]))


def inference(args, model, dataloader, graph, user_embedding):
    model.eval()
    k_list = args.metric_k
    scores = {}
    for k in k_list:
        scores['hit@' + str(k)] = 0
        scores['map@' + str(k)] = 0
    n_total_words = 0
    with torch.no_grad():
        for batch in dataloader:
            prediction, label = model(args, batch, graph, user_embedding)
            scores_batch, scores_len = Metrics(args).compute_metric(prediction, label.contiguous().view(-1))
            n_total_words += scores_len
            for k in k_list:
                scores['hit@' + str(k)] += scores_batch['hit@' + str(k)] * scores_len
                scores['map@' + str(k)] += scores_batch['map@' + str(k)] * scores_len
    for k in k_list:
        scores['hit@' + str(k)] = scores['hit@' + str(k)] / n_total_words
        scores['map@' + str(k)] = scores['map@' + str(k)] / n_total_words

    return scores


def main():
    args = parse_args()
    setup(args)

    os.makedirs(args.saved_model_path, exist_ok=True)
    logging.info("Training/Testing parameters: %s", args)
    train(args)


if __name__ == '__main__':
    main()
