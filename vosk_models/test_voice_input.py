import wave
import json
from vosk import Model, KaldiRecognizer
import io
import os
from pydub import AudioSegment

# List of models in order
models = [
    r"x:\SAD CORP\american sign language\vosk\vosk-model-small-en-us-0.15",
    r"x:\SAD CORP\american sign language\vosk\vosk-model-en-us-0.42-gigaspeech",
    r"x:\SAD CORP\american sign language\vosk\vosk-model-en-us-0.22"
]

# Audio file to transcribe
audio_path = r"x:\SAD CORP\american sign language\vosk\Hell.m4a"

if os.path.exists(audio_path):
    # Convert M4A to WAV
    audio = AudioSegment.from_file(audio_path)
    audio = audio.set_channels(1)  # Mono
    audio = audio.set_frame_rate(16000)  # 16kHz
    wav_data = io.BytesIO()
    audio.export(wav_data, format='wav')
    wav_data.seek(0)
    wf = wave.open(wav_data, 'rb')

    for model_path in models:
        if not os.path.exists(model_path):
            print(f"Model path {model_path} does not exist")
            continue
        
        model = Model(model_path)
        rec = KaldiRecognizer(model, wf.getframerate())
        transcription = ""

        wf.rewind()  # Reset to beginning for each model

        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                transcription += result.get('text', '') + ' '

        final_result = json.loads(rec.FinalResult())
        transcription += final_result.get('text', '')

        print(f"Transcription with {os.path.basename(model_path)}:", transcription.strip())
else:
    print("Hell.m4a not found")
