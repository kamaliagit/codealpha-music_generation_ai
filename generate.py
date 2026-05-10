import sys
import os

# 1. FORCE path for E: drive packages
sys.path.insert(0, r'E:\codeAlpha\music_gen\packages')

import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense
from music21 import instrument, note, stream, chord
from midi2audio import FluidSynth # Required for Option B

# Configuration Paths
WEIGHTS_PATH = r'E:\codeAlpha\music_gen\checkpoints\weights-improvement-92-0.2518.weights.h5'
NOTES_PATH = 'data/notes'
SOUNDFONT_PATH = r'E:\codeAlpha\music_gen\FluidR3_GM.sf2' # Path to your SoundFont
# Path to the actual FluidSynth executable
FLUIDSYNTH_EXE = r"E:\codeAlpha\music_gen\fluidsynth-v2.5.4-win10-x64-glib\fluidsynth-v2.5.4-win10-x64-glib\bin\fluidsynth.exe"

def generate():
    """ Generates a piano midi file and converts it to audio """
    with open(NOTES_PATH, 'rb') as filepath:
        notes = pickle.load(filepath)

    pitchnames = sorted(set(item for item in notes))
    n_vocab = len(pitchnames)

    # Recreate the 3-layer LSTM Architecture
    model = Sequential([
        LSTM(512, input_shape=(100, 1), return_sequences=True),
        Dropout(0.3),
        LSTM(512, return_sequences=True),
        Dropout(0.3),
        LSTM(512),
        Dense(256),
        Dropout(0.3),
        Dense(n_vocab, activation='softmax')
    ])

    print(f"Loading weights from: {WEIGHTS_PATH}")
    model.load_weights(WEIGHTS_PATH)

    # Prepare input sequences
    note_to_int = dict((note, number) for number, note in enumerate(pitchnames))
    sequence_length = 100
    network_input = []
    for i in range(0, len(notes) - sequence_length, 1):
        network_input.append([note_to_int[n] for n in notes[i:i + sequence_length]])

    start = np.random.randint(0, len(network_input)-1)
    int_to_note = dict((number, note) for number, note in enumerate(pitchnames))
    pattern = network_input[start]
    prediction_output = []

    print("Generating 500 notes...")
    for note_index in range(500):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(n_vocab)

        prediction = model.predict(prediction_input, verbose=0)
        index = np.argmax(prediction)
        result = int_to_note[index]
        prediction_output.append(result)

        pattern.append(index)
        pattern = pattern[1:]

    midi_filename = 'output_music.mid'
    create_midi(prediction_output, midi_filename)
    
    # Final step for Task 3: Save as Audio
    if os.path.exists(SOUNDFONT_PATH):
        convert_to_audio(midi_filename, 'output_music.wav')
    else:
        print("Warning: SoundFont not found. Audio conversion skipped.")

def create_midi(prediction_output, filename):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if ('.' in pattern) or pattern.isdigit():
            notes_in_chord = pattern.split('.')
            notes = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                notes.append(new_note)
            new_chord = chord.Chord(notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=filename)
    print(f"Success! MIDI saved as {filename}")

def convert_to_audio(midi_file, wav_file):
    """ Converts the MIDI file to a high-quality WAV audio file using manual path """
    print("Converting MIDI to Audio using FluidSynth...")
    
    # Create the FluidSynth object with your SoundFont
    fs = FluidSynth(SOUNDFONT_PATH)
    
    # MANUALLY point to the executable to bypass Windows Path issues
    fs.fluidsynth_path = FLUIDSYNTH_EXE 
    
    try:
        fs.midi_to_audio(midi_file, wav_file)
        print(f"Success! Audio saved as {wav_file}")
    except Exception as e:
        print(f"Error during conversion: {e}")

if __name__ == '__main__':
    generate()