import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

class TransformerBlock(layers.Layer):
    """
    A single Transformer Encoder Block.
    """
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential(
            [
                layers.Dense(ff_dim, activation="relu"),
                layers.Dense(embed_dim),
            ]
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=None): 
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training) 
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training) 
        return self.layernorm2(out1 + ffn_output)


class TokenAndPositionEmbedding(layers.Layer):
    """
    Combines token embeddings with positional embeddings.
    """
    def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_emb = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_emb = layers.Embedding(input_dim=maxlen, output_dim=embed_dim)

    def call(self, x):
        maxlen = tf.shape(x)[-1]
        positions = tf.range(start=0, limit=maxlen, delta=1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions

def create_transformer_sentiment_model(
    maxlen, vocab_size, embed_dim, num_heads, ff_dim, num_layers
):
    """
    Assembles the custom layers into a complete classification model.
    """
    inputs = layers.Input(shape=(maxlen,))
    x = TokenAndPositionEmbedding(maxlen, vocab_size, embed_dim)(inputs)
    
    for _ in range(num_layers):
        x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
    
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.1)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x) 
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

def prepare_input_data(text_input, tokenizer, maxlen):
    """Converts raw text input to a padded, numeric Keras tensor."""
    sequence = tokenizer.texts_to_sequences([text_input])
    padded_sequence = keras.preprocessing.sequence.pad_sequences(
        sequence, maxlen=maxlen, padding='post', truncating='post'
    )
    return padded_sequence

def predict_sentiment(model, token_ids):
    """Performs the prediction and formats the output."""
    
    prediction = model(token_ids, training=False).numpy()[0][0] 
    sentiment_label = "POSITIVE" if prediction > 0.5 else "NEGATIVE"
    
    print("\n--- Prediction Result ---")
    print(f"Raw Probability (Positive): **{prediction:.4f}**")
    print(f"Predicted Sentiment: **{sentiment_label}**")

if __name__ == "__main__":
    
    VOCAB_SIZE = 10000 
    MAX_LEN = 50       
    EMBED_DIM = 32     
    NUM_HEADS = 2      
    FF_DIM = 32        
    NUM_LAYERS = 2     

    tokenizer = keras.preprocessing.text.Tokenizer(num_words=VOCAB_SIZE, oov_token="<UNK>")
    
    # --- 20 labeled training samples (0=Negative, 1=Positive) ---
    train_sentences = [
        "I love this product", "This is terrible", "Absolutely fantastic service",
        "I hate this movie", "Amazing experience", "Worst product ever",
        "It was okay", "Not bad but not good either", "Excellent work, highly recommend",
        "Very disappointed with the purchase", "I am extremely happy with this", 
        "The movie was awful", "I am satisfied", "I regret buying this",
        "Best purchase I have made", "Horrible service", "Superb quality", 
        "Not impressed at all", "Totally worth it", "I dislike this item"
    ]
    train_labels = [1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0]
    
    tokenizer.fit_on_texts(train_sentences)
    
    print("--- Building Custom Transformer Model ---")
    model = create_transformer_sentiment_model(
        MAX_LEN, VOCAB_SIZE, EMBED_DIM, NUM_HEADS, FF_DIM, NUM_LAYERS
    )
    
    # --- Compile and train on small dataset ---
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    print("\nTraining model on sample dataset...")
    
    X_train = keras.preprocessing.sequence.pad_sequences(
        tokenizer.texts_to_sequences(train_sentences), maxlen=MAX_LEN, padding='post'
    )
    y_train = np.array(train_labels)
    
    model.fit(X_train, y_train, epochs=25, batch_size=4, verbose=1)
    print("Training completed!\n")
    
    # --- Interactive loop ---
    while True:
        try:
            input_sentence = input("Enter sentence (or type 'quit' to exit): \n> ")
            
            if input_sentence.lower() == 'quit':
                print("Exiting application. Goodbye!")
                break
            
            if not input_sentence.strip():
                continue

            # Preprocess the input
            token_ids = prepare_input_data(input_sentence, tokenizer, MAX_LEN)
            
            # Predict sentiment
            predict_sentiment(model, token_ids)
            
        except Exception as e:
            print(f"An error occurred: {e}")
            break
