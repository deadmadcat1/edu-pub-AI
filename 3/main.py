import keras.callbacks
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import Sequential
from keras.src.layers import Dense,Dropout
from keras.src.optimizers import SGD,Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def read_data(file_name):
    return pd.read_csv(f"{file_name}.csv", sep=',', encoding="utf-8").values


def train_neural_network(data: np.array, expected: np.array):
    model = Sequential()
    model.add(Dense(64, activation="relu"))
    model.add(Dense(80, activation="relu"))
    model.add(Dense(16, activation="relu"))
    model.add(Dense(1))

    model.compile(loss="mean_squared_error", optimizer=Adam(learning_rate=0.006969, clipnorm=0.25))

    train_data, val_data, train_exp, val_exp = train_test_split(data, expected, test_size=0.2, random_state=42)
    model.fit(x=train_data, y=train_exp, epochs=70,  batch_size=30,
              validation_data=(val_data,val_exp), callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss",
                                                                                           patience=10,
                                                                                           restore_best_weights=True,
                                                                                           verbose=1)])

    return model

def main():
    scalerin = MinMaxScaler()
    scalerout = MinMaxScaler()

    train_in = read_data(f"housing_x_train_98f137")
    train_out = read_data(f"housing_y_train_98f137")
    model = train_neural_network(scalerin.fit_transform(train_in),scalerout.fit_transform(train_out))


    test_in = read_data(f"housing_x_test_98f137")
    test_out = model.predict(scalerin.fit_transform(test_in))
    test_out = scalerout.inverse_transform(test_out)
    np.savetxt("housing_y_test.csv",test_out, delimiter=',', fmt="%g")

if __name__ == '__main__':
    main()