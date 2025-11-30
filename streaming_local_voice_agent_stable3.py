import os
import sounddevice as sd
import numpy as np
import psutil
import time
import subprocess
import threading
import queue
import sys
import whisper 
import ollama
import warnings
import re

# Suppress warnings
warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
SAMPLE_RATE = 16000
CHANNELS = 1
# Reduced silence duration for snappier response (was 2.0)
SILENCE_DURATION = 1.2    
OLLAMA_MODEL = "llama3.2" 
# How much louder than background noise you must speak to interrupt the bot.
# 1.5 = Sensitive (Easily interrupted)
# 3.0 = Robust (Hard to interrupt)
INTERRUPTION_FACTOR = 2.5 

# VOICE SETTINGS
TTS_VOICE = "Ava" 
TTS_SPEED = "175" 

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

    def get_avg_stats(self):
        if not self.stats: return 0, 0
        cpus = [s[1] for s in self.stats]
        rams = [s[2] for s in self.stats]
        return sum(cpus)/len(cpus), sum(rams)/len(rams)

class TTSWorker:
    """Handles Text-to-Speech in a separate thread to allow streaming and interruption"""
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
        # 1. Clear pending sentences
        with self.queue.mutex:
            self.queue.queue.clear()
        
        # 2. Kill the current 'say' process
        if self.current_process:
            try:
                self.current_process.terminate()
                self.current_process.wait(timeout=0.2)
            except Exception:
                pass
            self.current_process = None
        
        self.is_speaking = False
        # print("🛑 Interrupted TTS")

    def _worker_loop(self):
        while self.running:
            try:
                # Wait for a sentence to speak
                text = self.queue.get(timeout=0.1)
                self.is_speaking = True
                print(f"🔊 Playing: {text}")
                
                try:
                    # Use Popen instead of run so we can terminate it
                    self.current_process = subprocess.Popen(
                        ["say", "-v", TTS_VOICE, "-r", TTS_SPEED, text],
                        stderr=subprocess.DEVNULL
                    )
                    self.current_process.wait()
                except Exception:
                    # Fallback
                    subprocess.run(["say", text])
                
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
        print("⏳ Loading Whisper Model...")
        print("   (Forcing CPU for stability on M4)")
        try:
            self.stt_model = whisper.load_model("base", device="cpu")
        except Exception as e:
            print(f"❌ Error loading Whisper: {e}")
            sys.exit(1)
            
        self.audio_queue = queue.Queue()
        self.monitor = ResourceMonitor()
        self.tts = TTSWorker()
        
        # Calibration
        self.silence_threshold = 0.02 # Default fallback
        self.calibrate_mic()
        
        print("✅ Agent Ready. Press Ctrl+C to stop.")

    def calibrate_mic(self):
        print("\n🎤 Calibrating environment... (Please stay quiet for 1 second)")
        try:
            # Record 1 second of audio to measure background noise
            recording = sd.rec(int(SAMPLE_RATE * 1.0), samplerate=SAMPLE_RATE, channels=CHANNELS, blocking=True)
            sd.wait()
            
            # Find the max amplitude (noise floor)
            noise_floor = np.max(np.abs(recording))
            
            # Set threshold to 3x the noise floor to avoid false triggers
            # Ensure it's at least 0.02 to avoid super sensitive mics triggering on air
            self.silence_threshold = max(noise_floor * 3.0, 0.025)
            
            print(f"✅ Calibration Complete.")
            print(f"   Noise Floor: {noise_floor:.4f}")
            print(f"   Threshold:   {self.silence_threshold:.4f}")
            
        except Exception as e:
            print(f"⚠️ Calibration failed: {e}. Using default threshold.")

    def record_audio_until_silence(self):
        print("\n🎤 Listening... (Speak now)")
        audio_buffer = []
        silence_start_time = None
        has_speech = False
        
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=self._audio_callback):
            while True:
                data = self.audio_queue.get()
                audio_buffer.append(data)
                
                amplitude = np.max(np.abs(data))
                
                # LOGIC:
                # 1. If speaking: Interrupt if LOUDER (INTERRUPTION_FACTOR x threshold)
                # 2. If listening: Trigger if LOUD (1x threshold)
                
                is_speaking_loudly = amplitude > self.silence_threshold
                is_interrupting = amplitude > (self.silence_threshold * INTERRUPTION_FACTOR)

                if self.tts.is_speaking:
                    if is_interrupting:
                        print("🛑 Interrupting!")
                        self.tts.interrupt()
                        has_speech = True
                        silence_start_time = None
                elif is_speaking_loudly:
                    has_speech = True
                    silence_start_time = None
                
                # Silence Detection
                if not is_speaking_loudly and has_speech:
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
                
                # 2. Transcribe
                print(f"📝 Transcribing...")
                try:
                    result = self.stt_model.transcribe(audio_data, fp16=False, verbose=True) 
                    user_text = result['text'].strip()
                except Exception as e:
                    print(f"❌ Transcription Crash: {e}")
                    continue
                
                stt_time = time.time()
                
                # HALLUCINATION FILTER
                # Whisper often hallucinates these on silence/noise. Ignore them.
                hallucinations = ["you", "thank you.", "thanks.", "bye.", "the name.", "oh.", "it."]
                if not user_text or user_text.lower().strip() in hallucinations:
                    print(f"⚠️ Ignored noise/hallucination: '{user_text}'")
                    continue

                print(f"👤 User: {user_text}")
                print(f"⏱️ STT Latency: {(stt_time - start_time)*1000:.2f}ms")

                # 3. Stream LLM -> Buffer -> TTS
                print("🧠 Thinking & Speaking...")
                response_stream = ollama.chat(model=OLLAMA_MODEL, messages=[
                    {'role': 'user', 'content': user_text + " (Reply conversationally in 2 sentences max.)"}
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

                    if re.search(r'[.?!:\n]', token):
                        self.tts.speak(sentence_buffer)
                        sentence_buffer = ""
                
                if sentence_buffer.strip():
                    self.tts.speak(sentence_buffer)
                
                total_latency = (time.time() - start_time)
                avg_cpu, avg_ram = self.monitor.get_avg_stats()
                self.monitor.stats = [] 

        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.monitor.stop()
            self.tts.stop()

if __name__ == "__main__":
    agent = VoiceAgent()
    agent.run()
