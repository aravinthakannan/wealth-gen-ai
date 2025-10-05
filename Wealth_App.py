
import streamlit as st
import os
import re
import json
import pandas as pd
from pathlib import Path
import numpy as np
import pdfplumber
import faiss
from openai import OpenAI
# --- Voice Libraries ---
from utils import text_to_speech, autoplay_audio, speech_to_text
from audio_recorder_streamlit import audio_recorder
from streamlit_float import *
from builtins import float

# --- Data Directories ---
DATA_DIR = Path("Data")
JSON_DIR = DATA_DIR / 'json'

# --- OpenAI Client ---
client = OpenAI(base_url="http://localhost:3000/v1", api_key="lm-studio")

# --- Parsing and Processing Functions (from notebook) ---
def first_match(pattern, text, default=None):
    m = re.search(pattern, text, re.I | re.S)
    return m.group(1).strip() if m else default

def parse_fundsheet(block_text, csv_path=None):
    fund = {}
    fund['fund_name'] = first_match(r'(ICICI[^\n\r]*)', block_text) or 'Unknown Fund'
    fund['fund_description'] = first_match(r'\((An open ended[^\)]*?)\)', block_text)
    scheme = {}
    bench = {}
    if csv_path is not None:
        df = pd.read_csv(csv_path, header=None)
        df.columns = [str(c).strip().lower() for c in df.iloc[0]]
        df = df[1:]
        cagr_cols = [col for col in df.columns if 'cagr' in col]
        if not cagr_cols:
            cagr_cols = df.columns[-3:]
        def safe_float(val):
            try:
                return float(val)
            except Exception:
                return None
        if len(df) > 0:
            vals = df.iloc[0][cagr_cols].values
            scheme = {
                '1y': safe_float(vals[0]) if len(vals) > 0 else None,
                '3y': safe_float(vals[1]) if len(vals) > 1 else None,
                '5y': safe_float(vals[2]) if len(vals) > 2 else None
            }
        if len(df) > 1:
            vals = df.iloc[1][cagr_cols].values
            bench = {
                '1y': safe_float(vals[0]) if len(vals) > 0 else None,
                '3y': safe_float(vals[1]) if len(vals) > 1 else None,
                '5y': safe_float(vals[2]) if len(vals) > 2 else None
            }
    fund['scheme_returns'] = scheme
    fund['benchmark_returns'] = bench
    raw_text = (
        f"The fund '{fund['fund_name']}' is described as: {fund['fund_description']}. "
        f"The scheme returns are: 1 year = {scheme.get('1y', 'N/A')}, 3 years = {scheme.get('3y', 'N/A')}, 5 years = {scheme.get('5y', 'N/A')}. "
        f"The benchmark returns are: 1 year = {bench.get('1y', 'N/A')}, 3 years = {bench.get('3y', 'N/A')}, 5 years = {bench.get('5y', 'N/A')}."
    )
    fund['raw_text'] = raw_text
    return fund

def parse_outlookdocs(text):
    sections = {"Summary": "", "Recommendations": ""}
    if "Summary" in text:
        try:
            sections["Summary"] = text.split("Summary")[1].split("Recommendations")[0].strip()
        except:
            sections["Summary"] = text.split("Summary")[1].strip()
    if "Recommendations" in text:
        sections["Recommendations"] = text.split("Recommendations")[1].strip()
    highlights = re.findall(r"[A-Z][A-Za-z& ,’\-]+", text)
    highlights = [h.strip() for h in highlights if len(h.split()) <= 8]
    highlights = list(dict.fromkeys(highlights))
    return {
        "sections": sections,
        "highlights": highlights
    }

def process_fundsheets(pdf_file):
    with pdfplumber.open(pdf_file) as pdf:
        funds = []
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text(x_tolerance=1) or ''
            lines = text.splitlines()
            if lines and 'INDEX' in lines[0].strip().lower():
                continue
            tables = page.extract_tables()
            csv_path = None
            if tables and len(tables) > 0:
                df = pd.DataFrame(tables[0])
                csv_path = JSON_DIR / f"page_{page_num+1}_table_1.csv"
                df.to_csv(csv_path, index=False, header=False)
            fund = parse_fundsheet(text, csv_path=csv_path) if csv_path else parse_fundsheet(text)
            funds.append(fund)
    (JSON_DIR / 'funds.json').write_text(json.dumps(funds, indent=2))
    texts = [
        f"{fund['fund_name']}\n{fund.get('fund_description', '')}\n{fund.get('raw_text', '')}"
        for fund in funds
    ]
    vectors = []
    for t in texts:
        emb = client.embeddings.create(model="text-embedding-gguf", input=t)
        vectors.append(emb.data[0].embedding)
    X = np.array(vectors, dtype="float32")
    faiss.normalize_L2(X)
    index = faiss.IndexFlatIP(X.shape[1])
    index.add(X)
    faiss.write_index(index, str(DATA_DIR / "faiss_index.bin"))
    return funds

def process_outlookdocs(pdf_file):
    outlooks = []
    for_emb = []
    with pdfplumber.open(pdf_file) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text(x_tolerance=1) or ''
            outlook = parse_outlookdocs(text)
            outlook['page_num'] = page_num + 1
            summary = outlook['sections'].get('Summary', '')
            recommendations = outlook['sections'].get('Recommendations', '')
            highlights = '\n'.join(outlook.get('highlights', []))
            embed_text = f"{summary}\n{recommendations}\n{highlights}".strip()
            outlook['outlook_text'] = embed_text
            outlooks.append(outlook)
            for_emb.append(embed_text)
    (JSON_DIR / 'outlook.json').write_text(json.dumps(outlooks, indent=2))
    if for_emb:
        vectors = []
        for t in for_emb:
            emb = client.embeddings.create(model="text-embedding-gguf", input=t)
            vectors.append(emb.data[0].embedding)
        X = np.array(vectors, dtype="float32")
        faiss.normalize_L2(X)
        index = faiss.IndexFlatIP(X.shape[1])
        index.add(X)
        faiss.write_index(index, str(DATA_DIR / "faiss_outlook_index.bin"))
    return outlooks

process_fundsheets("C:\\Users\\Aravinthakannan.t\\OneDrive - MMC\\Desktop\\Hackathon\\Wealth Management\\Data\\Fundsheet\\Small.pdf")
process_outlookdocs("C:\\Users\\Aravinthakannan.t\\OneDrive - MMC\\Desktop\\Hackathon\\Wealth Management\\Data\\Market Insights\\Monthly Equity Outlook.pdf")

# --- Load Fundsheet and Outlook Data from JSON ---
with open(JSON_DIR / 'funds.json', 'r') as f:
    fund_sheets = json.load(f)
df = pd.DataFrame(fund_sheets)

with open(JSON_DIR / 'outlook.json', 'r') as f:
    outlook_docs = json.load(f)
outlook_df = pd.DataFrame(outlook_docs)

# --- App Config ---
st.set_page_config(page_title="Wealth Management Chatbot", page_icon="💰", layout="wide")

# --- Sidebar ---
st.sidebar.image("C:/Users/Aravinthakannan.t/OneDrive - MMC/Desktop/Hackathon/Wealth Management/oliver-wyman.png", width=200)
st.sidebar.markdown("""
**Ask anything about funds, markets, or outlooks!**

- 📈 Fund performance
- 📰 Market outlook
- 💡 Investment advice
""")

# --- Helper Functions (from notebook) ---
def embed_query(q):
    emb = client.embeddings.create(model="text-embedding-gguf", input=q)
    vec = np.array(emb.data[0].embedding).astype("float32")
    faiss.normalize_L2(vec.reshape(1, -1))
    return vec

def retrieve(query, top_k=3):
    idx = faiss.read_index(str(DATA_DIR / 'faiss_index.bin'))
    with open(JSON_DIR / 'funds.json', 'r') as f:
        funds = json.load(f)
    texts = [
        f"{fund['fund_name']}\n{fund.get('fund_description', '')}\n{fund.get('raw_text', '')}"
        for fund in funds
    ]
    q_emb = embed_query(query)
    D, I = idx.search(q_emb.reshape(1,-1), top_k)
    return [{
        "fund": funds[i],
        "text": texts[i],
        "score": float(D[0][j])
    } for j, i in enumerate(I[0]) if i >= 0]

def retrieve_outlook(query, top_k=2):
    idx = faiss.read_index(str(DATA_DIR / 'faiss_outlook_index.bin'))
    with open(JSON_DIR / 'outlook.json', 'r') as f:
        outlooks = json.load(f)
    texts = [o['outlook_text'] for o in outlooks]
    q_emb = embed_query(query)
    D, I = idx.search(q_emb.reshape(1,-1), top_k)
    return [{
        "outlook": outlooks[i],
        "text": texts[i],
        "score": float(D[0][j])
    } for j, i in enumerate(I[0]) if i >= 0]

def build_prompt(user_q, contexts, outlook_contexts=None):
    ctx = '\n\n---\n\n'.join([c['text'] for c in contexts])
    outlook_ctx = ''
    if outlook_contexts:
        outlook_ctx = '\n\n---\n\n'.join([c['text'] for c in outlook_contexts])
        ctx = ctx + '\n\n[Market Outlook]\n' + outlook_ctx if ctx else outlook_ctx
    instructions = (
        "You are a highly professional robo-advisor for clients of an asset management company. "
        "Only answer questions that are related to mutual funds, investments, markets, or financial outlooks. "
        "If the question is unrelated to these topics, politely respond: "
        "'Sorry, I can only answer questions about funds, investments, markets, or financial outlooks.' "
        "If the current question is a follow-up or depends on the previous question, use the previous question and answer as context. "
        "State only the recommendation briefly in one step, without mentioning subheadings. "
        "Then, provide reasoning (except for numbers) in one or two paragraphs, each not exceeding two lines. "
        "If you present any numbers (such as returns or performance), display them in a markdown table format. "
        "Be concise, combine rationale points, and ensure your response is clear, actionable, and reflects the standards of institutional financial advice."
    )
    prev_user_q = None
    prev_assistant_a = None
    # Try to get previous Q/A from session state if available
    import streamlit as st
    history = st.session_state.get('chat_history', [])
    # Find the last user and assistant messages before this one
    for msg in reversed(history[:-1]):
        if msg['role'] == 'assistant' and prev_assistant_a is None:
            prev_assistant_a = msg['content']
        elif msg['role'] == 'user' and prev_user_q is None:
            prev_user_q = msg['content']
        if prev_user_q and prev_assistant_a:
            break
    prev_ctx = ""
    if prev_user_q and prev_assistant_a:
        prev_ctx = f"\nPrevious Q: {prev_user_q}\nPrevious A: {prev_assistant_a}\n"
    return f"{instructions}\n{prev_ctx}\nContext:\n{ctx}\n\nQ: {user_q}\nA:"

def ask(question):
    ctxs = retrieve(question, top_k=4)
    outlook_ctxs = retrieve_outlook(question, top_k=2)
    prompt = build_prompt(question, ctxs, outlook_contexts=outlook_ctxs)
    resp = client.chat.completions.create(
        model="gguf@mxfp4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    content = resp.choices[0].message.content.strip()
    return content

# --- Chatbot UI ---

st.markdown("""
     <h1 class='main-header' style='display: flex; align-items: center;'>
         Wealth Management Assistant <span style='font-size:2.5rem; margin-left: 0.5rem;'>💰</span>
     </h1>
 """, unsafe_allow_html=True)
 
st.markdown("""
     <h2 class='subheader' style='display: flex; align-items: center;'>
         Ask your Financial Advisor <span style='font-size:2rem; margin-left: 0.5rem;'>🤖</span>
     </h2>
 """, unsafe_allow_html=True)


# --- Chatbot Introduction (Bob) ---
intro_message = {
    'role': 'assistant',
    'content': "Hey I am bob, I am your new wealth management advisor."
}
if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = [intro_message]
elif not st.session_state['chat_history'] or st.session_state['chat_history'][0]['content'] != intro_message['content']:
    st.session_state['chat_history'].insert(0, intro_message)

for msg in st.session_state['chat_history']:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])


# --- Voice Input Section ---

st.markdown("<h4>🎤 Or ask your question by voice:</h4>", unsafe_allow_html=True)

audio_bytes = audio_recorder(text="Record your question", icon_size="2x")

# --- Handle Voice Input ---
voice_question = None
if audio_bytes:
    with st.spinner("Transcribing your question..."):
        try:
            voice_question = speech_to_text(audio_bytes)  # now uses faster-whisper
        except Exception as e:
            st.error(f"Speech-to-text failed: {e}")

    if voice_question:
        st.session_state['chat_history'].append({'role': 'user', 'content': voice_question})
        with st.chat_message('user'):
            st.markdown(voice_question)

        with st.spinner('Thinking...'):
            answer = ask(voice_question)

        st.session_state['chat_history'].append({'role': 'assistant', 'content': answer})
        with st.chat_message('assistant'):
            st.markdown(answer)

        # Synthesize and autoplay audio answer (now uses gTTS)
        try:
            audio_response = text_to_speech(answer)
            autoplay_audio(audio_response)
        except Exception as e:
            st.warning(f"Text-to-speech failed: {e}")