import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_data(path):
    df = pd.read_csv(path)
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df = df.sort_values('Datetime')
    df.set_index('Datetime', inplace=True)
    return df

def clean_and_interpolate(df):
    df['AEP_MW'] = df['AEP_MW'].interpolate(method='linear')
    return df

def add_time_features(df):
    df['hour'] = df.index.hour
    df['day'] = df.index.day
    df['month'] = df.index.month
    df['day_of_week'] = df.index.dayofweek
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x>=5 else 0)
    return df

def scale_features(df):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df)
    df_scaled = pd.DataFrame(scaled, columns=df.columns, index=df.index)
    return df_scaled, scaler

def train_test_split(df_scaled, ratio=0.8):
    train_size = int(len(df_scaled) * ratio)
    train = df_scaled[:train_size]
    test = df_scaled[train_size:]
    return train, test
