from tensorflow.keras import layers, models, backend as K

def build_lstm_model(window_size: int, horizon: int = 1):
    model = models.Sequential([
        layers.Input(shape=(window_size, 1)),
        layers.LSTM(64, return_sequences=False),
        layers.Dense(horizon)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def build_gru_model(window_size: int, horizon: int = 1):
    model = models.Sequential([
        layers.Input(shape=(window_size, 1)),
        layers.GRU(64, return_sequences=False),
        layers.Dense(horizon)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

class AttentionLayer(layers.Layer):
    """Simple additive attention over time dimension."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='att_weight',
                                 shape=(input_shape[-1], 1),
                                 initializer='uniform',
                                 trainable=True)
        self.b = self.add_weight(name='att_bias',
                                 shape=(input_shape[1], 1),
                                 initializer='zeros',
                                 trainable=True)
        super().build(input_shape)

    def call(self, x):
        # x: (batch, time, features)
        e = K.tanh(K.dot(x, self.W) + self.b)  # (batch, time, 1)
        a = K.softmax(e, axis=1)               # attention weights
        context = x * a
        context = K.sum(context, axis=1)
        return context, a

def build_lstm_attention_model(window_size: int, horizon: int = 1):
    inputs = layers.Input(shape=(window_size, 1))
    x = layers.LSTM(64, return_sequences=True)(inputs)
    context, att_weights = AttentionLayer(name="attention_layer")(x)
    output = layers.Dense(horizon)(context)
    model = models.Model(inputs=inputs, outputs=[output, att_weights])
    model.compile(optimizer='adam', loss='mse')
    return model
