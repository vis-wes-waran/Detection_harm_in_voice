# gp_fixed.py
# child_safety_groq.py
import streamlit as st
import tempfile
import json
import re
from pathlib import Path
import os

# ------------------- 1. Local Whisper (faster-whisper – no API key) -------------------
@st.cache_resource
def load_whisper_model():
    try:
        from faster_whisper import WhisperModel
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        model = WhisperModel("large-v3", device=device, compute_type=compute_type)
        st.success(f"Loaded faster-whisper (large-v3) locally on {device}")
        return model
    except Exception as e:
        st.error(f"Failed to load faster-whisper: {e}\nInstall: pip install faster-whisper torch")
        return None

whisper_model = load_whisper_model()

def transcribe_local(audio_path: str) -> str:
    if not whisper_model:
        return ""
    with st.spinner("Transcribing locally with Whisper large-v3..."):
        segments, info = whisper_model.transcribe(audio_path, language="en", beam_size=5)
        text = " ".join(seg.text for seg in segments).strip()
    return text

# ------------------- 2. Groq SDK Classification (Cloud – Fast & Accurate) -------------------
def classify_with_groq(transcript: str) -> dict:
    GROQ_API_KEY = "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"
    if not GROQ_API_KEY:
        st.error("Set GROQ_API_KEY in Streamlit secrets.toml or environment.\nGet free key: https://console.groq.com/keys")
        return {"label": "unknown", "confidence": 0, "reason": "No Groq API key"}

    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
    except ImportError:
        st.error("Install Groq SDK: pip install groq")
        return {"label": "unknown", "confidence": 0, "reason": "Groq SDK not installed"}
    except Exception as e:
        st.error(f"Groq init failed: {e}")
        return {"label": "unknown", "confidence": 0, "reason": str(e)}

    system_prompt = """
You are a child safety classifier. Analyze the phone call transcript.
Return EXACTLY one JSON object:
{
  "label": "normal" or "harm" or "sexual abuse",
  "confidence": 0.0 to 1.0,
  "reason": "short explanation in 10 words or less"
}
Be very conservative: only "harm" if clearly blackmail, threat, abuse or extortion.
"""

    user_prompt = f'Transcript:\n"""{transcript}"""\n\nContext: Parent-child phone call. Classify harm vs normal. Respond with JSON only.'

    try:
        with st.spinner("Classifying with Groq (Llama 3.3 70B)..."):
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",  # Fastest high-accuracy model; alternatives: mixtral-8x7b-32768, llama3-70b-8192
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,
                max_tokens=300,
            )
            raw = response.choices[0].message.content.strip()
        return parse_json(raw)
    except Exception as e:
        st.error(f"Groq classification failed: {e}")
        return {"label": "error", "confidence": 0, "reason": str(e)}

def parse_json(text: str) -> dict:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass
    return {"label": "unknown", "confidence": 0, "reason": text[:200]}

# ------------------- Streamlit UI -------------------
st.set_page_config(page_title="Child Safety Call Classifier (Groq)", layout="centered")
st.title("Child Safety Call Classifier")
st.markdown("**Local Whisper Transcription + Groq Cloud Classification**  \nFast • Accurate • Free Tier Available")

uploaded = st.file_uploader("Upload audio (WAV/MP3/OGG/M4A)", type=["wav","mp3","ogg","m4a"])

if uploaded:
    suffix = Path(uploaded.name).suffix
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.getvalue())
    tmp.close()

    st.audio(uploaded.getvalue(), format=f"audio/{suffix[1:]}")

    if st.button("Analyze Call"):
        if not whisper_model:
            st.stop()

        # 1. Transcribe locally
        transcript = transcribe_local(tmp.name)
        if not transcript:
            st.error("Transcription failed – check audio file")
            st.stop()

        st.markdown("**Transcript**")
        st.code(transcript)

        # 2. Classify with Groq
        result = classify_with_groq(transcript)

        st.markdown("**Classification Result**")
        st.json(result)

        label = result.get("label", "").lower()
        conf = float(result.get("confidence", 0))

        if label == "harm" and conf >= 0.7:
            st.error(f"🚨 HIGH RISK – Blackmail/threat detected! (confidence: {conf:.2f})")
        elif label == "harm":
            st.warning(f"⚠️ Possible threat (confidence: {conf:.2f}) – manual review needed")
        else:
            st.success("✅ Call appears safe and normal")

        # Save history
        Path("history").mkdir(exist_ok=True)
        idx = len(list(Path("history").glob("*.json")))
        with open(f"history/{idx:04d}.json", "w") as f:
            json.dump({
                "file": uploaded.name,
                "transcript": transcript,
                "result": result
            }, f, indent=2)
        st.info("Saved to history/")

else:
    st.info("Upload an audio file to start. (≤60s recommended for best speed)")

# Sidebar: Setup Help
