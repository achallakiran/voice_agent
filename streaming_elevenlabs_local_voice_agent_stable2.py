import os
import sounddevice as sd
import numpy as np
import psutil
import time
import subprocess
import threading
import queue
import sys
import ollama
import warnings
import re
import torch
import soundfile as sf
import io
import requests
import base64
import tempfile
import json

# Import Deepgram Client only
from deepgram import DeepgramClient

# Suppress warnings
warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
# 🔑 LOAD API KEYS
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")

# Validation Check
if not DEEPGRAM_API_KEY or not ELEVENLABS_API_KEY:
    print("❌ Error: Missing API Keys.")
    print("Please export them in your terminal before running:")
    print('  export DEEPGRAM_API_KEY="your_key_here"')
    print('  export ELEVENLABS_API_KEY="your_key_here"')
    sys.exit(1)

# Audio Settings
SAMPLE_RATE = 16000
CHANNELS = 1
SILENCE_DURATION = 0.6    
OLLAMA_MODEL = "llama3.2" 

# --- ELEVENLABS CONFIG FOR INDIAN VOICE ---
# Voice: "Anamyaa" (Popular Indian Female for Customer Support)
# Backup options if you prefer others:
# - Kanika: "p9aflnsbBe1o0aDeQa97" (Relatable/Casual)
# - Priya:  "amiAXapsDOAiHJqbsAZj" (Young/Energetic)
ELEVENLABS_VOICE_ID = "1Z7Y8o9cvUeWq8oLKgMY" 

# Model: Multilingual v2 is REQUIRED for Hindi/Hinglish support
ELEVENLABS_MODEL_ID = "eleven_multilingual_v2" 

# VAD / Interruption Settings
VAD_START_CONFIDENCE = 0.7   
INTERRUPT_CONFIDENCE = 0.85  
INTERRUPT_CHUNKS = 12        
INTERRUPT_VOLUME = 0.05      

class ResourceMonitor:
    def __init__(self):
        self.running = False
        self.stats = []

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._monitor)
        self.thread.start()

    def stop(self):
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join()

    def _monitor(self):
        while self.running:
            cpu = psutil.cpu_percent(interval=0.5)
            ram = psutil.virtual_memory().percent
            self.stats.append((time.time(), cpu, ram))

class TTSWorker:
    """
    PIPELINED TTS WORKER:
    - Thread 1 (Generator): Fetches text, calls API, puts AUDIO in queue.
    - Thread 2 (Player): Fetches AUDIO, plays it.
    """
    def __init__(self):
        self.text_queue = queue.Queue()
        self.audio_queue = queue.Queue()
        self.running = True
        self.current_process = None
        self.is_speaking = False
        
        # Start the pipeline threads
        self.gen_thread = threading.Thread(target=self._generator_loop)
        self.play_thread = threading.Thread(target=self._player_loop)
        self.gen_thread.start()
        self.play_thread.start()

    def speak(self, text):
        if text.strip():
            self.text_queue.put(text)

    def interrupt(self):
        """Stops speech, clears text buffer AND audio buffer"""
        # 1. Clear queues
        with self.text_queue.mutex:
            self.text_queue.queue.clear()
        with self.audio_queue.mutex:
            self.audio_queue.queue.clear()
        
        # 2. Kill the active player
        if self.current_process:
            try:
                self.current_process.kill() 
                self.current_process.wait(timeout=0.1)
            except Exception:
                pass
            self.current_process = None
        self.is_speaking = False

    def _generate_elevenlabs_audio(self, text):
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
        
        payload = {
            "text": text,
            "model_id": ELEVENLABS_MODEL_ID,
            "voice_settings": {
                "stability": 0.4,       # Lower stability = more emotion/natural Hindi flow
                "similarity_boost": 0.6,
                "style": 0.0,
                "use_speaker_boost": True
            }
        }
        
        headers = {
            "xi-api-key": ELEVENLABS_API_KEY,
            "Content-Type": "application/json"
        }

        try:
            # stream=False to get the whole chunk at once for the player
            response = requests.post(url, json=payload, headers=headers)
            
            if response.status_code != 200:
                print(f"\n❌ ElevenLabs API Error: {response.text}")
                # Fallback note: If 401/Voice not found, ensure the voice is added to your library via web
                return None
            
            return response.content
            
        except Exception as e:
            print(f"\n❌ ElevenLabs TTS Exception: {e}")
        return None

    def _generator_loop(self):
        """Thread 1: Consumes Text -> Produces Audio Bytes"""
        while self.running:
            try:
                text = self.text_queue.get(timeout=0.1)
                print(f"🔊 Generating: {text}")
                audio_bytes = self._generate_elevenlabs_audio(text)
                if audio_bytes:
                    self.audio_queue.put(audio_bytes)
                self.text_queue.task_done()
            except queue.Empty:
                continue

    def _player_loop(self):
        """Thread 2: Consumes Audio Bytes -> Plays Sound"""
        while self.running:
            try:
                audio_bytes = self.audio_queue.get(timeout=0.1)
                self.is_speaking = True
                
                # Write to temp file for playback
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                    f.write(audio_bytes)
                    temp_filename = f.name
                
                try:
                    # 'afplay' for Mac, 'mpg123' or 'ffplay' for Linux/Windows
                    # You might need to install mpg123: brew install mpg123 or apt install mpg123
                    if sys.platform == "darwin":
                        cmd = ["afplay", temp_filename]
                    else:
                        cmd = ["mpg123", "-q", temp_filename] # -q for quiet

                    self.current_process = subprocess.Popen(
                        cmd, 
                        stderr=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL
                    )
                    self.current_process.wait()
                except Exception as e:
                    print(f"Error playing audio: {e}")
                
                try:
                    os.unlink(temp_filename)
                except:
                    pass
                
                self.current_process = None
                if self.audio_queue.empty():
                    self.is_speaking = False
                
                self.audio_queue.task_done()
            except queue.Empty:
                self.is_speaking = False
                continue

    def stop(self):
        self.running = False
        self.interrupt()
        self.gen_thread.join()
        self.play_thread.join()

class VoiceAgent:
    def __init__(self):
        print("⏳ Loading Models...")
        self.car_data = self._load_car_data()
        
        print("   - Connecting to Deepgram...")
        try:
            self.deepgram = DeepgramClient(api_key=DEEPGRAM_API_KEY)
        except Exception as e:
            print(f"❌ Error Init Deepgram: {e}")
            sys.exit(1)

        print("   - Silero VAD (Local Interruption Engine)")
        try:
            self.vad_model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                onnx=False
            )
            self.vad_model.eval() 
        except Exception as e:
            print(f"❌ Error loading Silero VAD: {e}")
            sys.exit(1)
            
        self.audio_queue = queue.Queue()
        self.monitor = ResourceMonitor()
        self.tts = TTSWorker()
        print("✅ Agent Ready. Speak in Hindi or English.")

    def _load_car_data(self):
        try:
            with open("car_service_data.json", "r") as f:
                data = json.load(f)
                return json.dumps(data, indent=2)
        except Exception as e:
            return "{}"

    def record_audio_until_silence(self):
        print("\n🎤 Listening... (Speak now)")
        audio_buffer = []
        silence_start_time = None
        has_speech = False
        interrupt_chunks = 0  
        
        CHUNK_SIZE = 512 
        
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, blocksize=CHUNK_SIZE, callback=self._audio_callback):
            while True:
                data_chunk = self.audio_queue.get()
                
                if len(data_chunk) != CHUNK_SIZE:
                    continue

                amplitude = np.max(np.abs(data_chunk))
                audio_tensor = torch.from_numpy(data_chunk.flatten()).float().unsqueeze(0)
                
                with torch.no_grad():
                    speech_prob = self.vad_model(audio_tensor, SAMPLE_RATE).item()
                
                audio_buffer.append(data_chunk)
                
                # LISTENING LOGIC 
                is_speech = speech_prob > VAD_START_CONFIDENCE
                
                # INTERRUPT LOGIC
                is_strong_speech = (speech_prob > INTERRUPT_CONFIDENCE) and (amplitude > INTERRUPT_VOLUME)

                if self.tts.is_speaking:
                    if is_strong_speech:
                        interrupt_chunks += 1
                        if interrupt_chunks >= INTERRUPT_CHUNKS:
                            print(f"🛑 Interrupting! (Conf: {speech_prob:.2f} | Vol: {amplitude:.3f})")
                            self.tts.interrupt()
                            has_speech = True
                            silence_start_time = None
                            interrupt_chunks = 0
                    else:
                        interrupt_chunks = 0
                elif is_speech:
                    has_speech = True
                    silence_start_time = None
                
                if has_speech and speech_prob < 0.3:
                    if silence_start_time is None:
                        silence_start_time = time.time()
                    
                    elapsed_silence = time.time() - silence_start_time
                    if elapsed_silence > SILENCE_DURATION:
                        print(f"\n✅ Detected {elapsed_silence:.1f}s silence. Processing.")
                        break
        
        return np.concatenate(audio_buffer).flatten().astype(np.float32)

    def _audio_callback(self, indata, frames, time, status):
        if status: print(status, file=sys.stderr)
        self.audio_queue.put(indata.copy())

    def run(self):
        self.monitor.start()
        try:
            while True:
                audio_data = self.record_audio_until_silence()
                
                duration_sec = len(audio_data) / SAMPLE_RATE
                if duration_sec < 0.5:
                    continue
                
                start_time = time.time()
                
                print(f"📝 Transcribing (Deepgram)...")
                try:
                    buffer = io.BytesIO()
                    sf.write(buffer, audio_data, SAMPLE_RATE, format='WAV')
                    buffer.seek(0)

                    url = "https://api.deepgram.com/v1/listen"
                    headers = {
                        "Authorization": f"Token {DEEPGRAM_API_KEY}",
                        "Content-Type": "audio/wav"
                    }
                    # detect_language=true is CRITICAL for mixed Hindi/English input
                    params = {
                        "model": "nova-2",
                        "detect_language": "true", 
                        "smart_format": "true"
                    }
                    
                    response = requests.post(url, headers=headers, params=params, data=buffer)
                    response.raise_for_status()
                    
                    data = response.json()
                    user_text = data['results']['channels'][0]['alternatives'][0]['transcript']
                    detected_lang = data['results']['channels'][0]['detected_language']
                    
                except Exception as e:
                    print(f"❌ Transcription Failed: {e}")
                    continue
                
                stt_time = time.time()
                
                if not user_text:
                    print("⚠️ No words detected.")
                    continue

                print(f"👤 User ({detected_lang}): {user_text}")
                print(f"⏱️ STT Latency: {(stt_time - start_time)*1000:.2f}ms")

                print("🧠 Thinking & Speaking...")
                
                # System prompt optimized for Hinglish/Hindi
                system_prompt = f"""
                You are 'Anamyaa', a helpful customer service agent for 'Royal Motors India'.
                
                CONTEXT DATA:
                {self.car_data}
                
                RULES:
                1. Your name is Anamyaa.
                2. Answer ONLY questions related to the car servicing details.
                3. LANGUAGE BEHAVIOR:
                   - If user speaks HINDI or HINGLISH -> Reply in HINDI (use Devanagari script).
                   - If user speaks ENGLISH -> Reply in Indian English.
                   - If mixed, prefer Hinglish or Hindi.
                
                Keep answers concise (max 2 sentences).
                """
                
                # Explicitly tell LLM the user's detected language to guide the response language
                lang_context = f" [User language detected: {detected_lang}. Match this language.]"
                
                response_stream = ollama.chat(model=OLLAMA_MODEL, messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_text + lang_context}
                ], stream=True)
                
                sentence_buffer = ""
                first_token_received = False
                
                for chunk in response_stream:
                    if not self.tts.running: 
                        break

                    if not first_token_received:
                        ttft = (time.time() - stt_time) * 1000
                        print(f"⚡ Time to First Token: {ttft:.2f}ms")
                        first_token_received = True
                    
                    token = chunk['message']['content']
                    sentence_buffer += token

                    # Split on punctuation (added Hindi danda '।')
                    if re.search(r'[.?!:\n।]', token):
                        self.tts.speak(sentence_buffer)
                        sentence_buffer = ""
                
                if sentence_buffer.strip():
                    self.tts.speak(sentence_buffer)
                
                self.monitor.stats = [] 

        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.monitor.stop()
            self.tts.stop()

if __name__ == "__main__":
    agent = VoiceAgent()
    agent.run()
