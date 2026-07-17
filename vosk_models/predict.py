import tkinter as tk
from tkinter import ttk, messagebox
import pyaudio
import wave
import json
import io
import os
import threading
import time
import cv2
from PIL import Image, ImageTk
from vosk import Model, KaldiRecognizer
from pydub import AudioSegment
import pickle
import pandas as pd
import numpy as np

class ASLVoiceTranslator:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("ASL Voice Translator")
        self.root.geometry("900x700")
        self.root.configure(bg='#f0f0f0')
        
        # Audio recording variables
        self.is_recording = False
        self.audio_data = []
        self.audio_format = pyaudio.paInt16
        self.audio_channels = 1
        self.audio_rate = 16000
        self.audio_chunk = 1024
        self.audio = pyaudio.PyAudio()
        self.stream = None
        
        # Load models and data
        self.load_models()
        
        # Create UI
        self.create_ui()
        
        # Video player
        self.current_video = None
        self.video_cap = None
        
    def load_models(self):
        """Load Vosk model and translation models"""
        try:
            # Load Vosk model
            self.vosk_model_path = r"..\vosk\vosk-model-en-us-0.42-gigaspeech"
            if not os.path.exists(self.vosk_model_path):
                messagebox.showerror("Error", f"Vosk model not found at {self.vosk_model_path}")
                self.root.quit()
                return
            
            self.vosk_model = Model(self.vosk_model_path)
            
            # Load ASL words
            with open("asl_words.txt", "r", encoding="utf-8") as f:
                self.asl_words = [w.strip().lower() for w in f.readlines() if w.strip()]
            
            # Load translation models
            self.embed_model = pickle.load(open("models/embed_model.pkl", "rb"))
            self.nn_model = pickle.load(open("models/eng_tamil_nn.pkl", "rb"))
            self.tamil_words = pickle.load(open("models/tamil_words.pkl", "rb"))
            
            # Load dataset
            self.dataset = pd.read_csv("eng_tamil_dataset.csv")
            
            print("All models loaded successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load models: {str(e)}")
            self.root.quit()
    
    def create_ui(self):
        """Create the user interface"""
        # Title
        title_label = tk.Label(self.root, text="ASL Voice Translator", 
                               font=("Arial", 20, "bold"), bg='#f0f0f0')
        title_label.pack(pady=10)
        
        # Instructions
        instructions = tk.Label(self.root, 
                               text="Press 'S' to start recording, 'SPACE' to stop recording",
                               font=("Arial", 12), bg='#f0f0f0')
        instructions.pack(pady=5)
        
        # Control buttons frame
        control_frame = tk.Frame(self.root, bg='#f0f0f0')
        control_frame.pack(pady=10)
        
        self.record_button = tk.Button(control_frame, text="Start Recording (S)", 
                                      command=self.toggle_recording,
                                      bg='#4CAF50', fg='white', 
                                      font=("Arial", 12), width=20)
        self.record_button.pack(side=tk.LEFT, padx=5)
        
        self.clear_button = tk.Button(control_frame, text="Clear", 
                                     command=self.clear_display,
                                     bg='#f44336', fg='white', 
                                     font=("Arial", 12), width=15)
        self.clear_button.pack(side=tk.LEFT, padx=5)
        
        # Status label
        self.status_label = tk.Label(self.root, text="Ready to record", 
                                    font=("Arial", 11), bg='#f0f0f0', fg='#666')
        self.status_label.pack(pady=5)
        
        # Results frame
        results_frame = tk.Frame(self.root, bg='white', relief=tk.RAISED, bd=1)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # English word label
        tk.Label(results_frame, text="English Word:", 
                font=("Arial", 12, "bold"), bg='white').pack(pady=(10, 5))
        self.english_label = tk.Label(results_frame, text="-", 
                                     font=("Arial", 14), bg='white', fg='#2196F3')
        self.english_label.pack()
        
        # Tamil word label
        tk.Label(results_frame, text="Tamil Translation:", 
                font=("Arial", 12, "bold"), bg='white').pack(pady=(10, 5))
        self.tamil_label = tk.Label(results_frame, text="-", 
                                   font=("Arial", 14), bg='white', fg='#FF5722')
        self.tamil_label.pack()
        
        # Video player frame
        self.video_frame = tk.Frame(results_frame, bg='black', width=400, height=300)
        self.video_frame.pack(pady=20)
        self.video_label = tk.Label(self.video_frame, text="ASL Video will appear here", 
                                   bg='black', fg='white', font=("Arial", 12))
        self.video_label.pack(expand=True)
        
        # Bind keyboard shortcuts
        self.root.bind('<s>', lambda e: self.start_recording())
        self.root.bind('<S>', lambda e: self.start_recording())
        self.root.bind('<space>', lambda e: self.stop_recording())
        
    def toggle_recording(self):
        """Toggle recording state"""
        if self.is_recording:
            self.stop_recording()
        else:
            self.start_recording()
    
    def start_recording(self):
        """Start audio recording"""
        if self.is_recording:
            return
        
        self.is_recording = True
        self.audio_data = []
        
        try:
            self.stream = self.audio.open(format=self.audio_format,
                                        channels=self.audio_channels,
                                        rate=self.audio_rate,
                                        input=True,
                                        frames_per_buffer=self.audio_chunk)
            
            self.record_button.config(text="Stop Recording (SPACE)", bg='#f44336')
            self.status_label.config(text="Recording... Press SPACE to stop", fg='#f44336')
            
            # Start recording in separate thread
            self.recording_thread = threading.Thread(target=self.record_audio)
            self.recording_thread.start()
            
        except Exception as e:
            self.is_recording = False
            messagebox.showerror("Error", f"Failed to start recording: {str(e)}")
    
    def record_audio(self):
        """Record audio data"""
        while self.is_recording:
            try:
                data = self.stream.read(self.audio_chunk)
                self.audio_data.append(data)
            except:
                break
    
    def stop_recording(self):
        """Stop recording and process audio"""
        if not self.is_recording:
            return
        
        self.is_recording = False
        self.record_button.config(text="Start Recording (S)", bg='#4CAF50')
        self.status_label.config(text="Processing audio...", fg='#FF9800')
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        
        # Process audio in separate thread
        processing_thread = threading.Thread(target=self.process_audio)
        processing_thread.start()
    
    def process_audio(self):
        """Process recorded audio and predict word"""
        try:
            # Convert audio data to WAV format
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, 'wb') as wf:
                wf.setnchannels(self.audio_channels)
                wf.setsampwidth(self.audio.get_sample_size(self.audio_format))
                wf.setframerate(self.audio_rate)
                wf.writeframes(b''.join(self.audio_data))
            
            wav_buffer.seek(0)
            wf = wave.open(wav_buffer, 'rb')
            
            # Recognize speech using Vosk
            rec = KaldiRecognizer(self.vosk_model, wf.getframerate())
            
            transcription = ""
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    result = json.loads(rec.Result())
                    transcription += result.get('text', '') + ' '
            
            final_result = json.loads(rec.FinalResult())
            transcription += final_result.get('text', '')
            
            wf.close()
            
            # Get the predicted word
            predicted_word = transcription.strip().lower()
            
            if predicted_word:
                self.root.after(0, self.handle_prediction, predicted_word)
            else:
                self.root.after(0, self.show_no_speech)
                
        except Exception as e:
            self.root.after(0, self.show_error, f"Audio processing error: {str(e)}")
    
    def handle_prediction(self, predicted_word):
        """Handle the predicted word"""
        # Check if word is in ASL words list
        if predicted_word in self.asl_words:
            # Translate to Tamil
            tamil_translation = self.translate_to_tamil(predicted_word)
            
            # Update UI
            self.english_label.config(text=predicted_word.capitalize())
            self.tamil_label.config(text=tamil_translation)
            
            # Play ASL video
            self.play_asl_video(predicted_word)
            
            self.status_label.config(text=f"Success! Word: {predicted_word}", fg='#4CAF50')
        else:
            self.show_word_not_covered(predicted_word)
    
    def translate_to_tamil(self, english_word):
        """Translate English word to Tamil using the trained model"""
        try:
            # Get embedding for the English word
            emb = self.embed_model.encode([english_word])
            
            # Find nearest neighbors
            dist, idx = self.nn_model.kneighbors(emb)
            
            # Get predicted Tamil word
            predicted_tamil = self.tamil_words[idx[0][0]]
            
            return predicted_tamil
        except Exception as e:
            print(f"Translation error: {e}")
            return "Translation error"
    
    def play_asl_video(self, word):
        """Play ASL video for the word"""
        try:
            # Construct video path
            video_path = f"../videos/{word}.mp4"
            
            if os.path.exists(video_path):
                self.current_video = video_path
                self.show_video_frame()
            else:
                # Try alternative video extensions
                for ext in ['.mkv', '.avi', '.mov']:
                    video_path = f"../videos/{word}{ext}"
                    if os.path.exists(video_path):
                        self.current_video = video_path
                        self.show_video_frame()
                        return
                
                # No video found
                self.video_label.config(text=f"No video found for '{word}'")
                
        except Exception as e:
            print(f"Video playing error: {e}")
            self.video_label.config(text="Error loading video")
    
    def show_video_frame(self):
        """Show a frame from the video"""
        if not self.current_video:
            return
        
        try:
            if self.video_cap:
                self.video_cap.release()
            
            self.video_cap = cv2.VideoCapture(self.current_video)
            
            if self.video_cap.isOpened():
                ret, frame = self.video_cap.read()
                if ret:
                    # Convert frame to RGB and resize
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_resized = cv2.resize(frame_rgb, (380, 280))
                    
                    # Convert to PIL Image and then to PhotoImage
                    image = Image.fromarray(frame_resized)
                    photo = ImageTk.PhotoImage(image=image)
                    
                    # Update video label
                    self.video_label.config(image=photo)
                    self.video_label.image = photo  # Keep a reference
                    
                    # Schedule next frame update
                    self.root.after(30, self.show_video_frame)
                else:
                    # Video ended, restart
                    self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.root.after(100, self.show_video_frame)
            else:
                self.video_label.config(text="Error opening video")
                
        except Exception as e:
            print(f"Video frame error: {e}")
            self.video_label.config(text="Error displaying video")
    
    def show_no_speech(self):
        """Show no speech detected message"""
        self.status_label.config(text="No speech detected", fg='#FF9800')
        self.english_label.config(text="No speech detected")
        self.tamil_label.config(text="-")
    
    def show_word_not_covered(self, word):
        """Show word not covered message"""
        self.status_label.config(text=f"Word '{word}' not covered yet", fg='#FF9800')
        self.english_label.config(text=word.capitalize())
        self.tamil_label.config(text="Word not covered yet")
        self.video_label.config(text=f"No ASL video for '{word}'")
    
    def show_error(self, error_msg):
        """Show error message"""
        self.status_label.config(text="Error occurred", fg='#f44336')
        messagebox.showerror("Error", error_msg)
    
    def clear_display(self):
        """Clear all display elements"""
        self.english_label.config(text="-")
        self.tamil_label.config(text="-")
        self.video_label.config(image="", text="ASL Video will appear here")
        self.video_label.image = None
        self.status_label.config(text="Ready to record", fg='#666')
        self.current_video = None
        
        if self.video_cap:
            self.video_cap.release()
            self.video_cap = None
    
    def run(self):
        """Run the application"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()
    
    def on_closing(self):
        """Clean up when closing the application"""
        if self.is_recording:
            self.stop_recording()
        
        if self.video_cap:
            self.video_cap.release()
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        
        self.audio.terminate()
        self.root.destroy()

if __name__ == "__main__":
    app = ASLVoiceTranslator()
    app.run()