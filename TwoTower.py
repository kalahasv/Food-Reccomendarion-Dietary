#!/usr/bin/env python
# coding: utf-8

import pickle
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from dataset import FoodDataset
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from tqdm import tqdm
import math
import plotly
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import mean_squared_error
import string
import random
import itertools

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

dataset = FoodDataset(load_recipe_meta=True, load_ingredients=True)
train, validation, test = random_split(dataset, [0.80, 0.10, 0.10])

batch_size = 4096
number_of_workers = 32
train_dataloader = DataLoader(train, batch_size=batch_size, shuffle=True, pin_memory=True,
                              num_workers=number_of_workers, persistent_workers=True)
validation_dataloader = DataLoader(validation, batch_size=batch_size, shuffle=True, pin_memory=True,
                                   num_workers=number_of_workers, persistent_workers=True)
test_dataloader = DataLoader(test, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=number_of_workers,
                             persistent_workers=False)


class TwoTower(nn.Module):
    def __init__(
            self, num_users, num_items, num_factors, user_vector_size, item_vector_size,
            user_layers, item_layers, final_layers=[], dropout=0.0
    ):
        super(TwoTower, self).__init__()

        # Embeddings
        self.user_embedding = nn.Embedding(num_users, num_factors)
        self.item_embedding = nn.Embedding(num_items, num_factors)

        # User tower
        self.user_tower = nn.Sequential()
        last_layer = num_factors + user_vector_size
        for layer in user_layers:
            self.user_tower.add_module(f"user_fc_{layer}", nn.Linear(last_layer, layer))
            self.user_tower.add_module(f"user_relu_{layer}", nn.ReLU())
            if dropout > 0.0:
                self.user_tower.add_module(f"user_dropout_{layer}", nn.Dropout(dropout))
            last_layer = layer

        # Item tower
        self.item_tower = nn.Sequential()
        last_layer = num_factors + item_vector_size
        for layer in item_layers:
            self.item_tower.add_module(f"item_fc_{layer}", nn.Linear(last_layer, layer))
            self.item_tower.add_module(f"item_relu_{layer}", nn.ReLU())
            if dropout > 0.0:
                self.item_tower.add_module(f"item_dropout_{layer}", nn.Dropout(dropout))
            last_layer = layer

        # Final combination layers
        last_layer = user_layers[-1] + item_layers[-1]
        final_layers.append(1)  # The output layer
        self.combination_layer = nn.Sequential()
        for layer in final_layers:
            self.combination_layer.add_module(f"final_fc_{layer}", nn.Linear(last_layer, layer))
            if layer != 1:
                self.combination_layer.add_module(f"final_relu_{layer}", nn.ReLU())
            if dropout > 0.0 and layer != 1:
                self.combination_layer.add_module(f"final_dropout_{layer}", nn.Dropout(dropout))
            last_layer = layer

        self._init_weights()

    def _init_weights(self):
        # Initialize embeddings
        nn.init.normal_(self.user_embedding.weight, mean=0, std=0.01)
        nn.init.normal_(self.item_embedding.weight, mean=0, std=0.01)

        # Initialize user and item towers
        for layer in list(self.user_tower) + list(self.item_tower):
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        # Initialize final combination layers
        for layer in self.combination_layer:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, user_index, item_index, user_vector, item_vector):
        # Embeddings
        user_embed = self.user_embedding(user_index)
        item_embed = self.item_embedding(item_index)

        # Concatenate embeddings with feature vectors
        user_input = torch.cat([user_embed, user_vector], dim=-1)
        item_input = torch.cat([item_embed, item_vector], dim=-1)

        # Tower outputs
        user_output = self.user_tower(user_input)
        item_output = self.item_tower(item_input)

        # Combine user and item towers
        combined_input = torch.cat([user_output, item_output], dim=-1)
        output = self.combination_layer(combined_input)

        return output


# Hyperparameters
num_epochs = 10
learning_rate = 0.000025
num_factors = 256
dropout = 0.1
layers = [160, 80]
final_layers = [40]
loss_function = nn.MSELoss()
sqrt_loss = False


def get_random(N=10):
    return ''.join(random.choices(string.ascii_letters, k=N))


def create_and_train(num_epochs, learning_rate, num_factors, dropout, layers, final_layers, sqrt_loss):
    run_id = get_random(10)
    writer = SummaryWriter(comment=f"{run_id}_e{num_epochs}_lr{learning_rate}_fac{num_factors}_do{dropout}")
    user_vector_size, item_vector_size = dataset.get_feature_vector_sizes()
    model = TwoTower(
        dataset.get_num_users(),
        dataset.get_num_recs(),
        num_factors,
        user_vector_size,
        item_vector_size,
        layers,
        layers,
        final_layers=final_layers,
        dropout=dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    loss_values = []
    validation_rmse = []
    train_step = 0

    for epoch in tqdm(range(num_epochs)):
        model.train()
        for batch_idx, (user_ids, rec_ids, user_vector, item_vector, target) in enumerate(train_dataloader):
            user_ids = user_ids.to(device, non_blocking=True)
            rec_ids = rec_ids.to(device, non_blocking=True)
            user_vector = user_vector.to(device, non_blocking=True)
            item_vector = item_vector.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(user_ids, rec_ids, user_vector, item_vector)
            if sqrt_loss:
                loss = torch.sqrt(loss_function(outputs, target))
            else:
                loss = loss_function(outputs, target)
            loss.backward()
            optimizer.step()

            # Record the training loss
            loss_val = loss.item()
            loss_values.append(loss_val)
            writer.add_scalar("Loss/Training", loss_val, train_step)
            train_step += 1

        # Evaluate on validation set
        model.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for user_ids, rec_ids, user_vector, item_vector, target in validation_dataloader:
                user_ids = user_ids.to(device, non_blocking=True)
                rec_ids = rec_ids.to(device, non_blocking=True)
                user_vector = user_vector.to(device, non_blocking=True)
                item_vector = item_vector.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True).unsqueeze(1)
                outputs = model(user_ids, rec_ids, user_vector, item_vector)
                all_preds.extend(outputs.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
            rmse = math.sqrt(mean_squared_error(all_targets, all_preds))
        validation_rmse.append(rmse)
        writer.add_scalar("RMSE/Validation", rmse, epoch)

    model.eval()
    all_test_preds = []
    all_test_targets = []

    with torch.no_grad():
        for user_ids, rec_ids, user_vector, item_vector, target in test_dataloader:
            user_ids = user_ids.to(device, non_blocking=True)
            rec_ids = rec_ids.to(device, non_blocking=True)
            user_vector = user_vector.to(device, non_blocking=True)
            item_vector = item_vector.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True).unsqueeze(1)

            # Get predictions
            outputs = model(user_ids, rec_ids, user_vector, item_vector)
            all_test_preds.extend(outputs.cpu().numpy())
            all_test_targets.extend(target.cpu().numpy())

    # Compute RMSE
    test_rmse = math.sqrt(mean_squared_error(all_test_targets, all_test_preds))
    writer.add_scalar("RMSE/Test", test_rmse, 0)
    print(f"Test RMSE: {test_rmse:.4f}")


def main():
    param_grid = {
        'num_epochs': [5, 10, 20, 25],
        'lr': [
            0.0005,
            0.00075,
            0.001,
            0.01,
            0.005,
            0.0001,
        ],
        # "factors": [
        #     32, 64, 128, 256
        # ],
        # "dropout": [
        #     0.1, 0.25
        # ]
    }
    keys, values = zip(*param_grid.items())
    param_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    for i, params in enumerate(param_combinations):
        this_num_epoch = params["num_epochs"]
        # this_num_factors = params["factors"]
        this_lr = params["lr"]
        # this_dropout = params["dropout"]
        print(f"Run {i}/{len(param_combinations)}")
        create_and_train(this_num_epoch, this_lr, 128, 0.1, [160, 80,40], [], False)


if __name__ == '__main__':
    main()
