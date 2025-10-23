#!/bin/bash
mkdir -p Dataset
curl -L -o Dataset/archive.zip https://www.kaggle.com/api/v1/datasets/download/shuyangli94/food-com-recipes-and-user-interactions
unzip Dataset/archive.zip -d Dataset
curl -L -o Dataset/pairs.parquet https://huggingface.co/datasets/lishuyang/recipepairs/resolve/main/pairs.parquet
curl -L -o Dataset/recipes.parquet https://huggingface.co/datasets/lishuyang/recipepairs/resolve/main/recipes.parquet
