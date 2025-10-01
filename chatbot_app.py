import os
# This line MUST be at the top to prevent a common library conflict error.
os.environ['KMP_DUPLICATE_LIB_OK']='True'

import speech_recognition as sr
import sys
import tempfile
from gtts import gTTS
from transformers import pipeline
import google.generativeai as genai
from emotion_analyzer import EmotionAnalyzer # NOTE: This depends on your local 'emotion_analyzer.py' file.
import csv
import time
from datetime import datetime
from pydub import AudioSegment
from pydub.playback import play

# --- AUDIO PLAYBACK SETUP ---
# IMPORTANT: You must find and paste the full path to your ffmpeg.exe here.
# This path is an EXAMPLE and might be different on your system.
# Use r"..." for the path string to handle backslashes correctly.
FFMPEG_PATH = r"C:\path\to\your\ffmpeg\bin\ffmpeg.exe" # <-- CHECK THIS PATH!
try:
    AudioSegment.converter = FFMPEG_PATH
    # Also set ffprobe explicitly and add to PATH for robust behavior
    os.environ['PATH'] = os.path.dirname(FFMPEG_PATH) + os.pathsep + os.environ.get('PATH', '')
    print("FFmpeg path set successfully.")
except FileNotFoundError:
    print(f"ERROR: FFmpeg not found at the specified path: {FFMPEG_PATH}")
    print("Please check the FFMPEG_PATH variable in the script.")
    exit()

# --- 1. SECURE CONFIGURATION ---
# This safely loads your key from the system's environment variables.
# HOW TO SET: In your terminal, run `setx GEMINI_API_KEY "YOUR_API_KEY_HERE"` and then restart the terminal.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    print("ERROR: The GEMINI_API_KEY environment variable is not set. Please set the key and restart.")
    exit()

genai.configure(api_key=GEMINI_API_KEY)


# --- 2. INITIALIZE MODELS (Done once at the start) ---
print("Initializing models. This may take a moment...")
asr_pipeline = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-medium.en",  # English-only variant avoids language auto-detection issues
)
emotion_engine = EmotionAnalyzer()
# --- THIS LINE WAS CORRECTED ---
gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest')
recognizer = sr.Recognizer() # Initialize the recognizer for smarter listening
print("\n--- All models initialized. Chatbot is ready! ---")


# --- 3. CORE CHATBOT FUNCTIONS ---
def listen_and_transcribe():
    """
    Listens for speech, stops on silence, and transcribes the audio.
    """
    with sr.Microphone() as source:
        print("\nListening... (I'll stop when you pause)")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=15)
        except sr.WaitTimeoutError:
            return "(No speech detected, listening again...)"

    print("Finished listening. Transcribing...")
    audio_data = audio.get_wav_data(convert_rate=16000)
    try:
        text = asr_pipeline(audio_data)["text"]
    except Exception as e:
        print(f"ASR pipeline error, falling back to Google SR: {e}")
        try:
            text = recognizer.recognize_google(audio, language="en-US")
        except Exception as e2:
            print(f"Fallback SR failed: {e2}")
            return ""
    print(f"You said: {text}")
    return text.strip()

def get_chatbot_response(user_text, emotions):
    """Generates a response from Gemini based on the user's text and rich emotion data."""
    print("Gemini is thinking...")
    emotion_str = ", ".join([f"{emo.capitalize()} ({score:.2f})" for emo, score in emotions.items()])

    # Simple motivational tone adjustment based on dominant emotion
    dominant = max(emotions, key=emotions.get)
    tone_tip = {
        'sadness': "Offer reassurance and remind them they are not alone.",
        'fear': "Focus on safety and small, manageable steps.",
        'anger': "Acknowledge feelings and encourage calm reflection.",
        'disgust': "Validate feelings and shift focus to helpful actions.",
        'surprise': "Maintain a calm, grounding presence.",
        'neutral': "Keep things supportive and open-ended."
    }.get(dominant, "Be empathetic and supportive.")

    prompt = f"""
    You are a compassionate and perceptive AI companion.
    The user's speech has just been analyzed. Their message is: "{user_text}"
    The analysis reveals the following potential emotions, ranked by likelihood: {emotion_str}.
    Guidance: {tone_tip}

    Respond in a natural, empathetic, and supportive way.
    - Acknowledge the user's message and their likely emotional state.
    - Ask gentle, open-ended questions to encourage conversation.
    - Keep your response concise and friendly.
    """
    try:
        response = gemini_model.generate_content(prompt)
        ai_text = response.text
        print(f"AI Response: {ai_text}")
        return ai_text
    except Exception as e:
        print(f"An error occurred with Gemini: {e}")
        return "I'm having a little trouble thinking right now. Could you say that again?"

def speak_response(text):
    """Converts the chatbot's text response to speech using a temporary file."""
    try:
        tts = gTTS(text=text, lang='en')
        temp_dir = tempfile.gettempdir()
        audio_file = os.path.join(temp_dir, "response.mp3")
        tts.save(audio_file)
        song = AudioSegment.from_mp3(audio_file)
        play(song)
        try:
            os.remove(audio_file)
        except Exception:
            pass
    except Exception as e:
        print(f"Error in text-to-speech: {e}")

def log_emotions_to_csv(timestamp_iso: str, text: str, emotions: dict, filepath: str = "emotion_log.csv"):
    """Log timestamped emotions and the user text to a CSV file.
    Writes only non-zero emotions; absent emotions are left blank instead of 0.0.
    """
    fields = ["timestamp", "text", "neutral", "sadness", "fear", "disgust", "surprise", "anger"]

    # Helper to format values: only keep non-zero; blank otherwise
    def fmt(label: str):
        val = emotions.get(label)
        if val is None:
            return ""
        # Treat very small values as zero to avoid noise
        return f"{val:.6f}" if val > 0.0 else ""

    row = {
        "timestamp": timestamp_iso,
        "text": text,
        "neutral": fmt("neutral"),
        "sadness": fmt("sadness"),
        "fear": fmt("fear"),
        "disgust": fmt("disgust"),
        "surprise": fmt("surprise"),
        "anger": fmt("anger"),
    }

    new_file = not os.path.exists(filepath)
    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# --- 4. MAIN CHAT LOOP ---
STOP_KEYWORDS = {"stop", "exit", "quit", "end", "bye"}

def prompt_input_choice() -> str:
    """Prompt the user to choose Text or Voice input for this turn."""
    while True:
        choice = input("Choose input: [T]ext or [V]oice (default V): ").strip().lower()
        if choice in ("t", "text"):
            return "text"
        if choice in ("v", "voice", ""):
            return "voice"
        print("Please enter T or V.")

def main(text_mode: bool | None = None):
    """Run the chatbot. text_mode=True forces Text; False forces Voice; None prompts each turn."""
    speak_response("Hello! I'm ready to listen. What's on your mind?")

    while True:
        # Decide input mode per turn
        if text_mode is None:
            mode = prompt_input_choice()
        else:
            mode = "text" if text_mode else "voice"

        if mode == "text":
            user_input = input("You: ").strip()
        else:
            user_input = listen_and_transcribe()

        if not user_input or len(user_input) < 3:
            continue

        # Stop controls: voice or text
        if any(k in user_input.lower() for k in STOP_KEYWORDS):
            speak_response("Goodbye for now. Take care!")
            print("Conversation stopped by user.")
            break

        # Emotion analysis and logging
        raw_emotions = emotion_engine.analyze(user_input)
        top_emotions = emotion_engine.synthesize_emotions(raw_emotions)
        print(f"Detected Emotions: {top_emotions}")
        timestamp = datetime.utcnow().isoformat()
        log_emotions_to_csv(timestamp, user_input, top_emotions)

        # Generate response and speak
        ai_response = get_chatbot_response(user_input, top_emotions)
        print(f"Bot: {ai_response}")
        speak_response(ai_response)

if __name__ == "__main__":
    force_text = ("--text" in sys.argv) or (os.getenv("CHATBOT_TEXT_MODE") == "1")
    force_voice = ("--voice" in sys.argv)
    if force_text and force_voice:
        print("Both --text and --voice provided; defaulting to per-turn choice.")
        text_mode_flag = None
    elif force_text:
        print("Starting chatbot in TEXT mode. Type your messages; type 'stop' to exit.")
        text_mode_flag = True
    elif force_voice:
        print("Starting chatbot in VOICE mode. Say 'stop' to exit.")
        text_mode_flag = False
    else:
        print("Starting chatbot with per-turn input choice. You can pick Text or Voice each turn.")
        text_mode_flag = None
    main(text_mode=text_mode_flag)