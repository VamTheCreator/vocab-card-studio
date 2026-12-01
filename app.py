import logging
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("vocab_studio")

app = FastAPI(title="Vocab Card Studio")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

VOCAB_INSTRUCTIONS = """
You are an expert English-to-Burmese vocabulary and speaking coach.
Given an English word, idiom, or phrase and a target level/tone, return accurate, clear, and helpful fields:
- term: the clean English word or phrase
- part_of_speech: e.g. noun, verb, phrasal verb, idiom, adjective
- simple_meaning: concise, clear English definition
- burmese_meaning: natural Burmese translation
- burmese_pronunciation: easy-to-read Burmese phonetic reading (for the English term)
- example_sentence: natural English example sentence matching the requested level/tone
- example_burmese: natural Burmese translation of the example sentence
Do not use ** markdown formatting inside any field.
"""

class VocabRequest(BaseModel):
    word_or_phrase: str
    level_tone: str = "Everyday (B1-B2)"

class VocabCard(BaseModel):
    term: str
    part_of_speech: str
    simple_meaning: str
    burmese_meaning: str
    burmese_pronunciation: str
    example_sentence: str
    example_burmese: str

@app.get("/")
def home():
    return FileResponse("static/vocab_studio.html")

@app.post("/api/vocab", response_model=VocabCard)
def generate_vocab_card(req: VocabRequest):
    cleaned_input = req.word_or_phrase.strip()
    level_tone = req.level_tone.strip() or "Everyday (B1-B2)"
    if not cleaned_input:
        raise HTTPException(status_code=400, detail="Please enter a word or phrase.")

    try:
        prompt = (
            f"Create a study vocabulary card for: {cleaned_input}\n"
            f"Target Level / Tone: {level_tone}"
        )
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=VOCAB_INSTRUCTIONS,
                response_mime_type="application/json",
                response_schema=VocabCard,
            ),
        )
        card: VocabCard = response.parsed
        if card is None:
            raise HTTPException(status_code=502, detail="Could not parse vocab card response.")

        logger.info(f"/api/vocab | term={cleaned_input!r} | level={level_tone!r}")
        return card
    except HTTPException:
        raise
    except APIError as e:
        logger.error(f"Gemini APIError: {e.code} - {e.message}")
        raise HTTPException(status_code=503, detail="AI service is temporarily busy. Please try again.")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Something went wrong while generating the card.")