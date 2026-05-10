import sys
import os

# 1. FORCE Python to look at your E: drive for TensorFlow first
sys.path.insert(0, r'E:\codeAlpha\music_gen\packages')

import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense, Activation
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

def train_network():
    # 2. Load preprocessed notes
    if not os.path.exists('data/notes'):
        print("Error: Run preprocess.py first to create data/notes.")
        return
        
    with open('data/notes', 'rb') as filepath:
        notes = pickle.load(filepath)

    # 3. Vocabulary Mapping
    pitchnames = sorted(set(item for item in notes))
    n_vocab = len(pitchnames)
    note_to_int = dict((note, number) for number, note in enumerate(pitchnames))

    sequence_length = 100 
    network_input, network_output = [], []

    # 4. Create Sequences
    for i in range(0, len(notes) - sequence_length, 1):
        network_input.append([note_to_int[n] for n in notes[i:i + sequence_length]])
        network_output.append(note_to_int[notes[i + sequence_length]])

    n_patterns = len(network_input)
    network_input = np.reshape(network_input, (n_patterns, sequence_length, 1)) / float(n_vocab)
    network_output = to_categorical(network_output, num_classes=n_vocab)

    # 5. LSTM Architecture
    model = Sequential([
        LSTM(512, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True),
        Dropout(0.3),
        LSTM(512, return_sequences=True),
        Dropout(0.3),
        LSTM(512),
        Dense(256),
        Dropout(0.3),
        Dense(n_vocab, activation='softmax')
    ])

    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')

    # --- SPACE SAVING FIX STARTS HERE ---
    
    # 6. Create a dedicated folder for checkpoints on E: drive
    checkpoint_dir = r"E:\codeAlpha\music_gen\checkpoints"
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    # Use .weights.h5 extension - it is much smaller than .keras or .h5 full models
    filepath = os.path.join(checkpoint_dir, "weights-improvement-{epoch:02d}-{loss:.4f}.weights.h5")

    checkpoint = ModelCheckpoint(
        filepath,
        monitor='loss', 
        verbose=1, 
        save_best_only=True, 
        mode='min',
        save_weights_only=True  # CRITICAL: This saves only the "brain" math, not the whole file structure
    )
    
    # --- SPACE SAVING FIX ENDS HERE ---

    print("Training started... Progress will be saved to E:\codeAlpha\music_gen\checkpoints")
    
    try:
        model.fit(network_input, network_output, epochs=100, batch_size=128, callbacks=[checkpoint])
        model.save('music_model.h5')
        print("Success! Final model saved as music_model.h5")
    except OSError as e:
        if "No space left on device" in str(e):
            print("\n!!! ERROR: Still out of space on C: Drive.")
            print("Please delete your browser cache or temporary files and try again.")
        else:
            raise e

if __name__ == "__main__":
    train_network()