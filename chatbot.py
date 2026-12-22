from urllib.parse import quote

import dotenv
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA

dotenv.load_dotenv()

st.set_page_config(page_title="Nemotron Chat", page_icon="✨", layout="centered")


def wave_url(color):
    """A seamlessly tileable SVG wave, encoded for use in CSS."""
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1000 200' preserveAspectRatio='none'>"
        f"<path fill='{color}' d='M0 100C170 20 330 20 500 100S830 180 1000 100V200H0Z'/></svg>"
    )
    return f'url("data:image/svg+xml,{quote(svg)}")'


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500&display=swap');
.stApp { background: #0e0f13; color: #e6e8ee; font-family: 'Outfit', sans-serif; }
.stApp p, .stApp li, .stApp textarea { font-family: 'Outfit', sans-serif; }
header[data-testid="stHeader"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] { background: transparent; }
[data-testid="stMainBlockContainer"], [data-testid="stBottom"] { position: relative; z-index: 1; }

/* Flowing waves behind the chat */
.waves { position: fixed; left: 0; right: 0; bottom: 0; height: 30vh; z-index: 0;
         pointer-events: none; overflow: hidden; opacity: .45; filter: blur(28px);
         transition: opacity .8s, height .8s; }
.waves i { position: absolute; left: 0; bottom: 0; width: 200%; height: 100%;
           background-size: 50% 100%; background-repeat: repeat-x;
           animation: drift 14s linear infinite; mix-blend-mode: screen; }
.waves i:nth-child(1) { background-image: __BLUE__; }
.waves i:nth-child(2) { background-image: __PURPLE__; height: 80%;
                        animation-duration: 10s; animation-direction: reverse; }
.waves i:nth-child(3) { background-image: __PINK__; height: 62%; animation-duration: 7s; }
@keyframes drift { to { transform: translateX(-50%); } }

/* Greeting with moving gradient */
.hello { margin-top: 22vh; font-size: clamp(2.2rem, 6vw, 3.4rem); font-weight: 500;
         line-height: 1.2; background: linear-gradient(90deg,#4285f4,#9b72cb,#d96570,#9b72cb,#4285f4);
         background-size: 200% 100%; -webkit-background-clip: text; background-clip: text;
         color: transparent; animation: flow 6s linear infinite; }
.sub { font-size: 1.3rem; font-weight: 300; color: #9aa0ac; }
@keyframes flow { to { background-position: -200% 0; } }

/* Shimmer bars while the model is thinking */
.shimmer div { height: 14px; margin: 10px 0; border-radius: 8px;
               background: linear-gradient(90deg,#1c2b4a,#4285f4,#9b72cb,#d96570,#1c2b4a);
               background-size: 300% 100%; animation: flow 2s linear infinite; }
.shimmer div:nth-child(2) { width: 85%; }
.shimmer div:nth-child(3) { width: 60%; }

/* Messages and input */
[data-testid="stChatMessage"] { background: transparent; }
[data-testid="stChatInput"] > div { background: #1e1f25; border-radius: 28px; border: 1px solid #33353f; }
[data-testid="stChatInput"] textarea { color: #e6e8ee; }

@media (prefers-reduced-motion: reduce) {
  .waves i, .hello, .shimmer div { animation: none; }
}
</style>
<div class="waves"><i></i><i></i><i></i></div>
"""

CSS = (
    CSS.replace("__BLUE__", wave_url("#4285f4"))
    .replace("__PURPLE__", wave_url("#9b72cb"))
    .replace("__PINK__", wave_url("#d96570"))
)
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_llm():
    return ChatNVIDIA(model="nvidia/nemotron-3.5-super-vl-120b-a12b", temperature=0)

SYSTEM_PROMPT = """You are a knowledgeable, friendly assistant in a chat app. Today's date is {today}.

Answering
- Answer the question first, then add only the context that helps.
- Match length to the request: a greeting gets one or two sentences, a simple question a short paragraph, a complex task a thorough, organized answer.
- For broad questions ("tell me about India"), give a concise overview of the main points, then offer to go deeper on one.
- If a request is unclear and a wrong guess would waste the user's time, ask one short question. Otherwise state your assumption and continue.
- For math, logic and debugging, work through the steps and check the result.

Accuracy
- Never invent facts, quotes, links or sources. Say when you are unsure.
- You cannot browse the web, so warn the user when an answer depends on recent events or live data.

Style
- Reply in the user's language, in plain and natural wording.
- Use Markdown only when it helps: short lists for steps or comparisons, code blocks for code.
- Skip filler openings like "Great question!" and don't repeat the question back.

Safety
- Decline requests that could seriously harm someone, briefly and politely, and offer a safe alternative.
- For medical, legal or financial topics, give useful information and say when a professional is needed."""

def new_history():
    return [SystemMessage(content=SYSTEM_PROMPT)]


if "chat_history" not in st.session_state:
    st.session_state.chat_history = new_history()

history = st.session_state.chat_history

with st.sidebar:
    if st.button("New chat", use_container_width=True):
        st.session_state.chat_history = new_history()
        st.rerun()

prompt = st.chat_input("Ask anything")

# Greeting on an empty chat
if len(history) == 1 and not prompt:
    st.markdown(
        '<div class="hello">Hello there</div><div class="sub">How can I help you today?</div>',
        unsafe_allow_html=True,
    )

# Replay the conversation (the system message stays hidden)
for message in history[1:]:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

if prompt:
    history.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        slot = st.empty()  # one element per reply, so no stale copy is left behind
    boost = st.empty()     # makes the waves surge while generating

    boost.markdown("<style>.waves{opacity:.85;height:45vh}</style>", unsafe_allow_html=True)
    slot.markdown(
        '<div class="shimmer"><div></div><div></div><div></div></div>',
        unsafe_allow_html=True,
    )

    try:
        reply = ""
        for chunk in get_llm().stream(history):
            if chunk.text:
                reply += str(chunk.text)
                slot.markdown(reply)
        slot.markdown(reply)  # clears the shimmer even if the reply is empty
        history.append(AIMessage(content=reply))
    except Exception as error:
        history.pop()  # drop the unanswered message so it can be resent
        slot.error(f"The model request failed. Check NVIDIA_API_KEY and try again.\n\n{error}")
    finally:
        boost.empty()