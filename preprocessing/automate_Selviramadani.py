import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess(input_path, output_path):
    # Load data
    df = pd.read_csv(input_path)

    # Drop kolom dengan banyak missing value
    df = df.dropna(axis=1, thresh=len(df)*0.5)

    # Isi missing value (numerik)
    df = df.fillna(df.mean(numeric_only=True))

    # Hapus duplikat
    df = df.drop_duplicates()

    # Encoding kategorikal
    df = pd.get_dummies(df, drop_first=True)

    # Pisahkan fitur & target
    X = df.drop('SalePrice', axis=1)
    y = df['SalePrice']

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Gabungkan kembali
    df_final = pd.concat(
        [pd.DataFrame(X_scaled), y.reset_index(drop=True)],
        axis=1
    )

    # Save hasil preprocessing
    df_final.to_csv(output_path, index=False)

if __name__ == "__main__":
    preprocess("../house_raw.csv", "house_preprocessing.csv")