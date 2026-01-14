import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


X_df = pd.read_csv("data/rna_seq.csv")
y_df = pd.read_csv("data/labels.csv")

print("RNA-seq shape (raw):", X_df.shape)
print("Labels shape (raw):", y_df.shape)



X_df = X_df.iloc[:, 1:]


y = y_df.iloc[:, 1]


df = X_df.copy()
df["label"] = y

print("Merged shape:", df.shape)
print(df.head())


X = df.drop("label", axis=1)
y = df["label"]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)
