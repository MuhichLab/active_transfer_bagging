import numpy as np, polars as pl
from ATBagging import ATBagging
cl = pl.col

random_seed = 1234
rng = np.random.default_rng(random_seed)

df = pl.read_parquet('data/pm25_X_y.parquet')

feature_labels = df.columns[1:-1]
target_labels = df.columns[-1]

Xtr = df[feature_labels][:1000].to_numpy()
ytr = df[target_labels][:1000].to_numpy()

Xpool = df[feature_labels][1000:].to_numpy()

atb = ATBagging(random_seed=1234)
atb.fit(Xtr,ytr)
upselection_results = atb.upselect(Xpool)
print(upselection_results.indices)