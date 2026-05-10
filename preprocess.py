import glob
import pickle
import os
from music21 import converter, instrument, note, chord

def get_notes():
    notes = []

    # Automatically creates the 'data' folder if it is missing
    if not os.path.exists('data'):
        os.makedirs('data')

    # Locate all midi files in your folder
    files = glob.glob("midi_data/*.mid")
    
    if not files:
        print("Error: No MIDI files found in 'midi_data/' folder!")
        return

    for file in files:
        print(f"Parsing {file}...")
        try:
            # Load the MIDI file
            midi = converter.parse(file)
            
            # Separate by instrument and pick the first part (usually the melody)
            s2 = instrument.partitionByInstrument(midi)
            if s2: 
                notes_to_parse = s2.parts[0].recurse()
            else: 
                notes_to_parse = midi.flat.notes

            for element in notes_to_parse:
                # If the element is a single Note, store its pitch
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                # If the element is a Chord, store the notes separated by dots
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))
        except Exception as e:
            print(f"Could not parse {file}: {e}")

    # Save the list of notes into a pickle file for the training script
    with open('data/notes', 'wb') as filepath:
        pickle.dump(notes, filepath)

    print(f"Success! Total notes extracted: {len(notes)}")
    return notes

if __name__ == "__main__":
    get_notes()