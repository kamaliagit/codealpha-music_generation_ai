# Task 3: AI Music Generation with LSTM

## 🎵 Project Overview
This project uses a Deep Learning approach (LSTM) to generate original piano music. It parses MIDI data, trains a neural network to recognize patterns, and generates new compositions that can be saved as MIDI and WAV files.

## 🚀 Features
- **LSTM Neural Network:** Trained using TensorFlow/Keras.
- **Data Handling:** MIDI processing via the `music21` library.
- **Audio Output:** Automated conversion from MIDI to WAV using FluidSynth.

## 🛠️ Requirements
- Python 3.13
- TensorFlow
- Music21
- Midi2Audio
- FluidSynth (External Dependency)

## 📦 Installation & Usage
1. Clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt