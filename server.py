# main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os, io, torch, numpy as np, soundfile as sf
from dotenv import load_dotenv

# --- Google Gemini Imports ---
from google import genai
from google.genai import types
from typing import AsyncGenerator

# --- ML Imports for Emotion Detection ---
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

# --- Kokoro TTS ---
from kokoro import KPipeline

# Load environment variables
load_dotenv()

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Gemini Setup ---
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

grounding_tool = types.Tool(google_search=types.GoogleSearch())
config = types.GenerateContentConfig(tools=[grounding_tool])

# --- Emotion Classifier (XGBoost or any pre-trained ML model) ---
emotion_model = joblib.load("emotion_xgb.pkl")  # Pretrained XGBoost model
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# --- Kokoro TTS Setup ---
device = "cuda" if torch.cuda.is_available() else "cpu"
pipeline = KPipeline(lang_code="a", device=device)

# --- Conversation Memory ---
conversation_history = []

class ChatRequest(BaseModel):
    text: str

class TTSRequest(BaseModel):
    text: str
    voice: str = "af_bella"
    speed: float = 1.0


# -------- EMOTION DETECTION ----------
def detect_emotion(text: str) -> str:
    features = vectorizer.transform([text])
    prediction = emotion_model.predict(features)[0]
    return prediction


# -------- CHATBOT PIPELINE ----------
@app.post("/chat")
async def chat(data: ChatRequest):
    try:
        # Step 1: Detect emotion
        emotion = detect_emotion(data.text)

        # Step 2: Add to conversation memory
        conversation_history.append({"user": data.text, "emotion": emotion})

        # Step 3: Build prompt for Gemini
        prompt = (
            f"The user said: '{data.text}'\n"
            f"The detected emotion is: {emotion}.\n"
            "Respond empathetically using Markdown, considering the emotion "
            "and past conversation history:\n"
            f"{conversation_history}"
        )

        async def generate_stream() -> AsyncGenerator[str, None]:
            response = client.models.generate_content_stream(
                model="gemini-2.5-flash",
                contents=[prompt],
                config=config
            )
            for chunk in response:
                if hasattr(chunk, "candidates") and chunk.candidates:
                    candidate = chunk.candidates[0]
                    if hasattr(candidate, "content") and candidate.content.parts:
                        for part in candidate.content.parts:
                            if hasattr(part, "text") and part.text:
                                yield part.text

        return StreamingResponse(generate_stream(), media_type="text/markdown")

    except Exception as e:
        return {"error": str(e)}


# -------- TTS PIPELINE ----------
@app.post("/tts")
async def tts(request: TTSRequest):
    try:
        audio_data = []
        for _, _, audio in pipeline(request.text, voice=request.voice, speed=request.speed):
            if not isinstance(audio, np.ndarray):
                audio = np.array(audio)
            audio_data.extend(audio)

        audio_data = np.array(audio_data)
        buf = io.BytesIO()
        sf.write(buf, audio_data, 24000, format="WAV")
        buf.seek(0)

        return Response(content=buf.read(), media_type="audio/wav")
    except Exception as e:
        return {"error": str(e)}


@app.get("/")
def home():
    return {"message": "Emotion-Aware Chatbot API is running!"}
