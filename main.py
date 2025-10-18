# ─── Standard Library ──────────────────────────────────────────────────────────
import asyncio
import io
import os
from pathlib import Path

# ─── Third-Party ───────────────────────────────────────────────────────────────
import nest_asyncio
import numpy as np
from openai import OpenAI
import resampy         # high-quality sample-rate conversion
import soundfile as sf # reads many audio formats into float32 arrays
from agents import Agent, Runner
from agents.tracing import set_tracing_disabled
from IPython.display import Audio, display
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Disable tracing to avoid sending telemetry to OpenAI servers
set_tracing_disabled(True)

# ───────────────────────────────────────────────────────────────────────────────
nest_asyncio.apply()

# ✏️  Put your key in an env-var or just replace the call below.
BASE_URL = "https://mkp-api.fptcloud.com"
API_KEY = os.getenv("API_KEY")
STT_MODEL_NAME = "whisper-large-v3-turbo"
LLM_MODEL_NAME = "gpt-oss-20b"

# Set OpenAI SDK environment variables (required by openai-agents)
os.environ["OPENAI_API_KEY"] = API_KEY
os.environ["OPENAI_BASE_URL"] = BASE_URL

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
print("✅ OpenAI client ready")


AUDIO_PATH = Path('/Users/hoangnt2601/Desktop/ncp-modas/dataset/data/common_voice_vi_30519758.mp3')  # change me

if AUDIO_PATH.exists():
    display(Audio(str(AUDIO_PATH)))
else:
    print('⚠️ Provide a valid audio file')


# ── 1 · agent that replies in English ---------------------------------------
en_agent = Agent(
    name="Assistant-EN",
    instructions=(
        "You MUST respond ONLY in English. Your task is to translate Vietnamese text to English. "
        "Provide ONLY the English translation in a single sentence. Do NOT explain, do NOT add commentary, "
        "do NOT respond in Vietnamese. Just the English translation."
    ),
    model=LLM_MODEL_NAME,
)

# ── 2 · Simple voice interaction using HTTP transcription ------------------
async def process_audio(audio_path: Path):
    """Process audio file using regular HTTP transcription (not WebSocket)."""
    
    print(f"\n🎤 Transcribing audio from: {audio_path.name}")
    
    # Transcribe using regular HTTP API
    with audio_path.open('rb') as f:
        transcription_result = client.audio.transcriptions.create(
            file=f,
            model=STT_MODEL_NAME,
            language='vi',  # Vietnamese
            response_format='verbose_json',
        )
    
    # Extract the text from the response
    transcription_text = transcription_result.text
    
    print(f"\n[User]: {transcription_text}")
    print("[Assistant]: ", end="", flush=True)
    
    # Get response from agent using Runner
    response = await Runner.run(
        starting_agent=en_agent,
        input=transcription_text,
    )
    
    # Print the response
    if response.final_output:
        print(response.final_output, flush=True)
    else:
        # Fallback to printing messages
        for message in response.new_messages:
            if hasattr(message, 'content'):
                print(message.content, flush=True)
    
    return transcription_text, response

if __name__ == "__main__":
    # Run the simple version
    asyncio.run(process_audio(AUDIO_PATH))