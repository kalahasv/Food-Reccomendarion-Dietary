from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from tqdm import tqdm
import json
import plotly
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import datetime
import calendar
import math
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from sentence_transformers import SentenceTransformer
import h5py
import ast
import pickle
import random

INTERACTIONS_TRAIN = "Dataset/interactions_train.csv"
INTERACTIONS_TEST = "Dataset/interactions_test.csv"
RAW_INTERACTIONS = "Dataset/RAW_interactions.csv"
RAW_RECIPES = "Dataset/RAW_recipes.csv"
INTERACTIONS_VALIDATION = "Dataset/interactions_validation.csv"
COMMENT_CACHE = "Dataset/comments_cache.h5"
RECIPE_ID_CACHE = "Dataset/recipe_id_cache.pkl"
RECIPE_CACHE = "Dataset/recipe_cache.npy"
INGREDIENT_CACHE = "Dataset/ingredient_cache.npy"
USER_SCALER = "Dataset/user_scaler.pkl"
ITEM_SCALER = "Dataset/item_scaler.pkl"
RESTR_PAIRS = 'Dataset/pairs.parquet"
RESTR_RECIPES = "Dataset/recipes.parquet"


TO_PLOT = False

def plot_rating_distribution(user_to_rec, rec_to_user):
    no_of_ratings_users, users_freq = np.unique(np.array([len(item.keys()) for item in user_to_rec.values()]),
                                                return_counts=True)
    no_of_ratings_rec, rec_freq = np.unique(np.array([len(item.keys()) for item in rec_to_user.values()]),
                                            return_counts=True)

    # Create a figure with two subplots
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Distribution of Ratings per User", "Distribution of Ratings per Recipe"))

    # Bar plot for user ratings
    fig.add_trace(
        go.Bar(x=no_of_ratings_users, y=users_freq, name='User Ratings'),
        row=1, col=1
    )

    # Bar plot for book ratings
    fig.add_trace(
        go.Bar(x=no_of_ratings_rec, y=rec_freq, name='Recipe Ratings'),
        row=1, col=2
    )

    # Update layout with buttons
    fig.update_layout(
        title_text="Distribution of Ratings",
        updatemenus=[
            {
                "buttons": [
                    {
                        "args": [
                            {"yaxis.type": "log", "xaxis.type": "log", "yaxis2.type": "log", "xaxis2.type": "log"}],
                        "label": "Log Scale",
                        "method": "relayout"
                    },
                    {
                        "args": [{"yaxis.type": "linear", "xaxis.type": "linear", "yaxis2.type": "linear",
                                  "xaxis2.type": "linear"}],
                        "label": "Linear Scale",
                        "method": "relayout"
                    },
                ],
                "direction": "down",
                "showactive": True,
            }
        ]
    )
    # Update layout
    # fig.update_layout(title_text="Distribution of Ratings")
    fig.update_xaxes(title_text="Ratings", row=1, col=1, type='log')
    fig.update_yaxes(title_text="No. of Users", row=1, col=1, type='log')
    fig.update_xaxes(title_text="Ratings", row=1, col=2, type='log')
    fig.update_yaxes(title_text="No. of Recipes", row=1, col=2, type='log')

    # Show the plots
    fig.show()


def get_recipes(recipes, load_recipe_meta=False, embedding_batch_size=512, load_ingredients=False):
    recipes_map = {}
    rec_ids = recipes[:, 1]
    extra_data = []
    ingredients = []
    id_path = Path(RECIPE_ID_CACHE)
    meta_path = Path(RECIPE_CACHE)
    ing_path = Path(INGREDIENT_CACHE)

    if id_path.exists() and (meta_path.exists() or not load_recipe_meta) and (ing_path.exists() or not load_ingredients):
        print("Found Recipe id cache, loading it")
        with open(RECIPE_ID_CACHE, 'rb') as file:
            recipes_map = pickle.load(file)
    else:
        for i in tqdm(range(recipes.shape[0]), "Parsing Recipes"):
            recipes_map[rec_ids[i]] = recipes[i, :]
            if not meta_path.exists() and load_recipe_meta:
                name = recipes[i, 0]
                description = recipes[i, 9]
                extra_data.append(f"Name: {name} \n {description}")
            if not ing_path.exists() and load_ingredients:
                ingredient = ", ".join(ast.literal_eval(recipes[i, 10]))
                tags = ", ".join(ast.literal_eval(recipes[i, 5]))
                ingredients.append(f"{ingredient} \n {tags}")
        with open(RECIPE_ID_CACHE, 'wb') as file:
            pickle.dump(recipes_map, file)

    recipe_meta = None
    if load_recipe_meta:
        if meta_path.exists():
            print("Found recipe cache, loading it")
            recipe_meta = np.load(RECIPE_CACHE, allow_pickle=True).item()
        else:
            extra_data = np.array(extra_data)
            print("Could not find recipe cache, generating it")
            rec_embed = np.zeros((extra_data.shape[0], 384), dtype=np.float32)
            model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            for i in tqdm(range(0, extra_data.shape[0], embedding_batch_size),
                          "Generating embeddings for recipes"):
                batch = extra_data[i:i + embedding_batch_size]
                embeddings = model.encode(batch)
                rec_embed[i:i + embedding_batch_size] = embeddings
            recipe_meta = {}
            for i in range(0, extra_data.shape[0]):
                recipe_meta[rec_ids[i]] = rec_embed[i]
            np.save(RECIPE_CACHE, recipe_meta)

    ingredients_data = {}
    if load_ingredients:
        if ing_path.exists():
            print("Found ingredients cache, loading it")
            ingredients_data = np.load(INGREDIENT_CACHE, allow_pickle=True).item()
        else:
            ingredients = np.array(ingredients)
            print("Could not find ingredients+tags cache, generating it")
            ing_embed = np.zeros((ingredients.shape[0], 384), dtype=np.float32)
            model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            for i in tqdm(range(0, ingredients.shape[0], embedding_batch_size),
                          "Generating embeddings for ingredients+tags"):
                batch = ingredients[i:i + embedding_batch_size]
                embeddings = model.encode(batch)
                ing_embed[i:i + embedding_batch_size] = embeddings
            ingredients_data = {}
            for i in range(0, ingredients.shape[0]):
                ingredients_data[rec_ids[i]] = ing_embed[i]
            np.save(INGREDIENT_CACHE, ingredients_data)
    return recipes_map, recipe_meta, ingredients_data


def create_set(data):
    user_to_rec = {}
    rec_to_user = {}
    user_ids = data[:, 0]
    rec_ids = data[:, 1]
    rating = data[:, 3]
    for i in tqdm(range(data.shape[0]), "Creating Sets"):
        user_data = user_to_rec.get(user_ids[i], {})
        user_data[rec_ids[i]] = rating[i]
        user_to_rec[user_ids[i]] = user_data

        book_data = rec_to_user.get(rec_ids[i], {})
        book_data[user_ids[i]] = rating[i]
        rec_to_user[user_ids[i]] = book_data
    return user_to_rec, rec_to_user


def parse_date(date_str):
    date = datetime.datetime.strptime(date_str, '%Y-%m-%d')
    day_of_year = date.timetuple().tm_yday
    days_in_year = 366 if calendar.isleap(date.year) else 365
    sin_day = math.sin(2 * math.pi * day_of_year / days_in_year)
    cos_day = math.cos(2 * math.pi * day_of_year / days_in_year)
    month = date.month
    sin_month = math.sin(2 * math.pi * month / 12)
    cos_month = math.cos(2 * math.pi * month / 12)
    return sin_day, cos_day, sin_month, cos_month, date.year


class FoodDataset(Dataset):
    def __init__(self, to_plot=TO_PLOT, load_comments=False, embedding_batch_size=512, load_recipe_meta=False,
                 load_ingredients=False):
        self.load_comments = False  # hack, im sorry :(
        # interactions_train = pd.read_csv(INTERACTIONS_TRAIN)
        
        
        user_to_u = {}
        recipe_to_i = {}
        
        self.interactions_raw = pd.read_csv(RAW_INTERACTIONS).to_numpy()
        self.recipes_raw = pd.read_csv(RAW_RECIPES).to_numpy()
        user_to_rec, rec_to_user = create_set(self.interactions_raw)
        self.recipes_data, self.recipe_name_desc, self.ingredients = get_recipes(self.recipes_raw,
                                                                                 load_recipe_meta=load_recipe_meta,
                                                                                 embedding_batch_size=embedding_batch_size,
                                                                                 load_ingredients=load_ingredients)
        self.load_recipe_meta = load_recipe_meta
        self.load_ingredients = load_ingredients

        self.restrictions_pairs = pd.read_parquet(RESTR_PAIRS)
        self.restrictions_recipes = pd.read_parquet(RESTR_RECIPES)
        
        
        i = 0
        u = 0
        for idx in range(self.interactions_raw.shape[0]):
            this_user_id = self.interactions_raw[idx, 0]
            this_rec_id = self.interactions_raw[idx, 1]
            if this_user_id not in user_to_u:
                user_to_u[this_user_id] = u
                u = u + 1
            if this_rec_id not in recipe_to_i:
                recipe_to_i[this_rec_id] = i
                i = i + 1
                
        if to_plot:
            plot_rating_distribution(user_to_rec, rec_to_user)
        self.user_to_u = user_to_u
        self.recipe_to_i = recipe_to_i

        user_scaler_path = Path(USER_SCALER)
        item_scaler_path = Path(ITEM_SCALER)
        if user_scaler_path.exists() and item_scaler_path.exists():
            print("Found both scalers cached, loading them")
            with open(USER_SCALER, 'rb') as file:
                self.user_scaler = pickle.load(file)
            with open(ITEM_SCALER, 'rb') as file:
                self.item_scaler = pickle.load(file)
        else:
            print("Could not find scalars, building them")
            self.user_scaler = StandardScaler()
            self.item_scaler = StandardScaler()

            # maybe this might be incorrect, but fine for now
            user_raws = []
            item_raws = []
            self.restr_users = {} #stores vegan users and their mapping to a random food restriction 
            for idx in tqdm(range(len(self)), "Standardizing Vectors"):
                _, _, user_raw, _, item_raw, _, _ = self.get_raw_data(idx) 
                user_raws.append(user_raw)
                item_raws.append(item_raw)
            user_raws = np.vstack(user_raws)
            item_raws = np.vstack(item_raws)
            self.user_scaler.fit(user_raws)
            self.item_scaler.fit(item_raws)
            with open(USER_SCALER, 'wb') as file:
                pickle.dump(self.user_scaler, file)
            with open(ITEM_SCALER, 'wb') as file:
                pickle.dump(self.item_scaler, file)

        if load_comments:
            self.load_comments = load_comments
            comment_cache = Path(COMMENT_CACHE)
            if comment_cache.exists():
                print("Found comment cache, loading it")
                comments_file = h5py.File(COMMENT_CACHE, 'r')
                self.comments = comments_file["comments"][:]
            else:
                print("Could not find cache, generating it")
                self.comments = np.zeros((self.interactions_raw.shape[0], 384), dtype=np.float32)
                model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
                for i in tqdm(range(0, self.interactions_raw.shape[0], embedding_batch_size),
                              "Generating embeddings for comments"):
                    batch = self.interactions_raw[i:i + embedding_batch_size, 4]
                    embeddings = model.encode(batch)
                    self.comments[i:i + embedding_batch_size] = embeddings
                h5f = h5py.File(COMMENT_CACHE, 'w')
                h5f.create_dataset("comments", data=self.comments)
                h5f.close
    

    #note: create a duplicate user if coin flip succeeds and swap all of their recipes-> need map from old user to copied user to make sure ids match up since getting the raw data goes through each line rather than a user:[interations] map
    

    def get_raw_data(self, item): #gets raw data of the user and item. swaps item_id with most similar recipe if the user_ID. 
        
        user_id = self.interactions_raw[item, 0]     
        item_id = self.interactions_raw[item, 1]
        
        recipe_info = self.recipes_data[item_id]
        rating = self.interactions_raw[item, 3]
        
        time_to_prep = recipe_info[2]
        rated_day = self.interactions_raw[item, 2]
        rating_sin_day, rating_cos_day, rating_sin_month, rating_cos_month, rating_year = parse_date(rated_day)
        recipe_release_day = recipe_info[4]
        recipe_sin_day, recipe_cos_day, recipe_sin_month, recipe_cos_month, recipe_year = parse_date(recipe_release_day)
        recipe_nutrition = json.loads(recipe_info[6])
        number_of_steps = recipe_info[7]
        number_of_ingredients = recipe_info[11]
        u = self.user_to_u[user_id]
        i = self.recipe_to_i[item_id]
        user_raw = np.array([rating_year, ], dtype=np.float32)
        user_clean = np.array([rating_sin_day, rating_cos_day, rating_sin_month, rating_cos_month], dtype=np.float32)
        
        item_raw = [time_to_prep, number_of_steps, number_of_ingredients, recipe_year]
        item_raw.extend(recipe_nutrition)
        item_raw = np.array(item_raw, dtype=np.float32)
        item_clean = np.array([recipe_sin_day, recipe_cos_day, recipe_sin_month, recipe_cos_month, ], dtype=np.float32)
        if self.load_comments:
            user_clean = np.hstack([user_clean, self.comments[item, :]])
        if self.load_recipe_meta:
            item_clean = np.hstack([item_clean, self.recipe_name_desc[item_id]])
        if self.load_ingredients:
            item_clean = np.hstack([item_clean, self.ingredients[item_id]])
        # item_clean = [] # not required for now
        # return u, i, np.array(feature_vector, dtype=np.float32), np.array(rating, dtype=np.float32)


        #swap user id 
        rand_num = random.random()

        restr_id = user_id + self.get_num_users()
        
        if restr_id  not in self.restr_users(): #assign catagory tag if none yet
                flat_list = [item for sublist in self.restrictions_recipes['categories'] for item in sublist]
                unique_values = pd.Series(flat_list).unique()
                random_value = random.choice(unique_values)
                self.restr_users[restr_id] = random_value
                
        #find list of recipes that match item id + category tag 
        filtered_recipes = self.restrictions_pairs.loc[(self.restr_users[restr_id] in self.restrictions_pairs['Categories'] ) and (self.restrictions_pairs['base'] == item_id )]

        #choose top iou score
        max_score = max_score = filtered_recipes['Score'].max()
        substitute_recipe = filtered_recipes[filtered_recipes['name_iou'] == max_score].sample(n=1)

        #replacement information
        #user_id -> restr_id
        #u->sequential id -> if treating this as a different user, they would need to be included in the self.user_to_i or just return as user_id? doing user_id for now.
        #i->sequential id -> should this recipe id have to be added as well? How to make it sequential besides adding every alternative recipe to the initial set?
        #user_raw/user_clean -> time, stays the same
        #item_raw needs to be changed  item_raw = [time_to_prep, number_of_steps, number_of_ingredients, recipe_year]
        sub_id = int(substitute_recipe['target'].iloc[0]) 
        sub = recipe_pairs_df[recipe_pairs_df['id'] == new_id]

        sub_number_of_steps = len(sub['steps'].str.split(';').tolist()[0])
        sub_number_of_ingredients = len(sub['ingredients'].iloc[0])

        sub_item_raw = [time_to_prep, sub_number_of_steps, sub_number_of_ingredients,recipe_year]
        sub_item_raw.extend(recipe_nutrition)
        sub_item_clean = np.array([recipe_sin_day, recipe_cos_day, recipe_sin_month, recipe_cos_month, ], dtype=np.float32)
        
        if self.load_ingredients:
            item_clean = np.hstack([item_clean, self.ingredients[item_id]]) #fix this to be sub recipe info
        
        
        return u, i, user_raw, user_clean, item_raw, item_clean, rating

    def __getitem__(self, item):
        u, i, user_raw, user_clean, item_raw, item_clean, rating = self.get_raw_data(item)
        user = self.user_scaler.transform(user_raw.reshape((1, -1)))
        item = self.item_scaler.transform(item_raw.reshape((1, -1)))
        user_vec = np.hstack((user.flatten(), user_clean))
        item_vec = np.hstack((item.flatten(), item_clean))
        return u, i, user_vec, item_vec, np.array(rating, dtype=np.float32)

    def __len__(self):
        return self.interactions_raw.shape[0]

    def get_num_users(self):
        return len(self.user_to_u.keys())

    def get_num_recs(self):
        return len(self.recipe_to_i.keys())

    def get_feature_vector_sizes(self):
        _, _, user_vector, item_vector, _ = self[0]
        return len(user_vector), len(item_vector)


def print_list(items):
    result = []
    for item in items:
        if isinstance(item, np.ndarray):
            result.append(f"{item.shape}")
        else:
            result.append(str(item))
    print(" ".join(result))


if __name__ == '__main__':
    this_dataset = FoodDataset(load_comments=False, load_recipe_meta=True, load_ingredients=True)
    print(this_dataset[10])
    print_list(this_dataset[100])
    print(this_dataset.get_num_users(), this_dataset.get_num_recs())
    print(len(this_dataset))
