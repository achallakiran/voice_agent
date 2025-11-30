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

# Import Deepgram Client only (Options can be a dict)
from deepgram import DeepgramClient

# Suppress warnings
warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
# 🔑 LOAD API KEYS FROM ENVIRONMENT VARIABLES
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")

# Validation Check
if not DEEPGRAM_API_KEY or not SARVAM_API_KEY:
    print("❌ Error: Missing API Keys.")
    print("Please export them in your terminal before running:")
    print('  export DEEPGRAM_API_KEY="your_key_here"')
    print('  export SARVAM_API_KEY="your_key_here"')
    sys.exit(1)

# Audio Settings
SAMPLE_RATE = 16000
CHANNELS = 1
SILENCE_DURATION = 1.2    
OLLAMA_MODEL = "llama3.2" 

# VAD / Interruption Settings
VAD_START_CONFIDENCE = 0.7   # Needs 70% confidence to START listening
INTERRUPT_CONFIDENCE = 0.85  # Needs 85% confidence to INTERRUPT
INTERRUPT_CHUNKS = 12        # Needs ~380ms of sustained speech
INTERRUPT_VOLUME = 0.05      # Volume threshold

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
    Handles Sarvam AI TTS generation and playback in a background thread.
    """
    def __init__(self):
        self.queue = queue.Queue()
        self.running = True
        self.current_process = None
        self.is_speaking = False
        self.thread = threading.Thread(target=self._worker_loop)
        self.thread.start()

    def speak(self, text):
        if text.strip():
            self.queue.put(text)

    def interrupt(self):
        """Stops the current speech and clears the queue"""
        with self.queue.mutex:
            self.queue.queue.clear()
        
        if self.current_process:
            try:
                self.current_process.kill() # Force kill for instant stop
                self.current_process.wait(timeout=0.1)
            except Exception:
                pass
            self.current_process = None
        self.is_speaking = False

    def _detect_language(self, text):
        """Simple heuristic to detect Hindi vs English based on script"""
        if re.search(r'[\u0900-\u097F]', text):
            return "hi-IN"
        return "en-IN"

    def _generate_sarvam_audio(self, text):
        """Calls Sarvam AI API to generate audio"""
        url = "https://api.sarvam.ai/text-to-speech"
        
        target_lang = self._detect_language(text)
        
        payload = {
            "inputs": [text],
            "target_language_code": target_lang,
            "speaker": "anushka",            
            "pace": 1.0,
            "speech_sample_rate": 16000,
            "enable_preprocessing": True,
            "model": "bulbul:v2"             
        }
        headers = {
            "api-subscription-key": SARVAM_API_KEY,
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, json=payload, headers=headers)
            
            if response.status_code != 200:
                print(f"\n❌ Sarvam API Error ({response.status_code}): {response.text}")
                return None
                
            response.raise_for_status()
            data = response.json()
            if "audios" in data and len(data["audios"]) > 0:
                return base64.b64decode(data["audios"][0])
        except Exception as e:
            print(f"\n❌ Sarvam TTS Exception: {e}")
        return None

    def _worker_loop(self):
        while self.running:
            try:
                text = self.queue.get(timeout=0.1)
                self.is_speaking = True
                print(f"🔊 Generating: {text}")
                
                audio_bytes = self._generate_sarvam_audio(text)
                
                if audio_bytes:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                        f.write(audio_bytes)
                        temp_filename = f.name
                    
                    try:
                        self.current_process = subprocess.Popen(
                            ["afplay", temp_filename], 
                            stderr=subprocess.DEVNULL
                        )
                        self.current_process.wait()
                    except Exception:
                        try:
                            self.current_process = subprocess.Popen(["mpv", "--no-terminal", temp_filename])
                            self.current_process.wait()
                        except:
                            print("❌ Error: No audio player found")
                    
                    os.unlink(temp_filename)
                
                self.current_process = None
                self.is_speaking = False
                self.queue.task_done()
            except queue.Empty:
                continue

    def stop(self):
        self.running = False
        self.interrupt()
        self.thread.join()

class VoiceAgent:
    def __init__(self):
        print("⏳ Loading Models...")
        
        # Load Car Data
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
        print("✅ Agent Ready. Press Ctrl+C to stop.")

    def _load_car_data(self):
        """Loads customer data from JSON file"""
        try:
            with open("car_service_data.json", "r") as f:
                data = json.load(f)
                print("📋 Car Service Data Loaded")
                return json.dumps(data, indent=2)
        except Exception as e:
            print(f"⚠️ Could not load car_service_data.json: {e}")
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
                
                is_speech = speech_prob > VAD_START_CONFIDENCE
                is_strong_speech = (speech_prob > INTERRUPT_CONFIDENCE) and (amplitude > INTERRUPT_VOLUME)

                if self.tts.is_speaking:
                    if is_strong_speech:
                        interrupt_chunks += 1
                        if interrupt_chunks >= INTERRUPT_CHUNKS:
                            print(f"🛑 Interrupting! (Conf: {speech_prob:.2f})")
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
                # 1. Listen
                audio_data = self.record_audio_until_silence()
                
                duration_sec = len(audio_data) / SAMPLE_RATE
                if duration_sec < 0.5:
                    continue
                
                start_time = time.time()
                
                # 2. Transcribe (Deepgram)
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

                # 3. Think (Llama) & Speak (Sarvam)
                print("🧠 Thinking & Speaking...")
                
                system_prompt = f"""
                You are 'Siri', a helpful customer service agent for 'Royal Motors India'.
                
                CONTEXT DATA (Use this to answer questions):
                {self.car_data}
                
                RULES:
                1. Your name is Siri.
                2. ONLY answer questions related to the car servicing details provided above.
                3. If asked about anything else (weather, politics, life), politely say you don't have that information.
                4. LANGUAGE:
                   - If user speaks English, reply in English.
                   - If user speaks Hindi, reply in Hindi (Devanagari).
                   - If user speaks Hinglish, reply in Hinglish.
                
                Keep answers concise (max 2 sentences).
                """
                
                lang_context = f" [User is speaking {detected_lang}. Reply in {detected_lang}.]"
                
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
