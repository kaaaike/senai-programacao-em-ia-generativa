import pandas as pd
import numpy as np
import tensorflow as tf

dados = pd.read_csv('dados.csv')

X = dados[['ano']].values
Y = dados[['vendas']].values

X = X - 2022
Y = Y / 1000

modelo = tf.keras.Sequential([
    tf.keras.Input(shape = (1,)),
    tf.keras.layers.Dense(1)
])

modelo.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate = 0.01),
    loss = 'mean_squared_error'
)

modelo.fit(
    X,
    Y,
    epochs = 1000,
    verbose = 0
)

ano_futuro = np.array([[2026-2022]])
previsao = modelo.predict(
    ano_futuro,
    verbose = 0
)

vendas_previstas = previsao[0][0] * 1000
print(vendas_previstas)