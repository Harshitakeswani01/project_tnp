import streamlit as st
from rag_back import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, SystemMessage
import uuid

# ***************** Utility functions ***************

def generate_thread_id():
    return uuid.uuid4()

def reset_chat(chat_name: str):
    st.session_state['message_history'] = []
    st.session_state['thread_id'] = chat_name
    add_thread(chat_name)



def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    return chatbot.get_state(config={'configurable': {'thread_id': thread_id}}).values['messages']

# ***************** Session State *****************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if "thread_id" not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id() 

# Always reload all threads from checkpointer on page load
st.session_state['chat_threads'] = retrieve_all_threads()

# If no current thread_id, generate one
if "thread_id" not in st.session_state:
    st.session_state['thread_id'] = uuid.uuid4()
    if st.session_state['thread_id'] not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(st.session_state['thread_id'])


if "persona" not in st.session_state:
    st.session_state['persona'] = "Professional/Mentor"  # default persona

def add_thread(thread_name):
    if thread_name not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_name)


# ***************** Sidebar UI ******************

st.sidebar.title("🤖Lumina Chatbot")

st.sidebar.header("Start New Chat")

# Button click sets a flag to show text input
if st.sidebar.button("New Chat"):
    st.session_state['new_chat_flag'] = True

# Show text input only if flag is True
if st.session_state.get('new_chat_flag', False):
    chat_name = st.sidebar.text_input("Enter Chat Name:", key="new_chat_name")
    if chat_name:
        reset_chat(chat_name)
        st.session_state['new_chat_flag'] = False  # hide input after creating chat



# Persona selection dropdown
st.sidebar.header("Select Persona")
persona_options = ["Calm", "Energetic", "Fun", "Friend", "Professional/Mentor", "Angry"]
st.session_state['persona'] = st.sidebar.selectbox("Choose Persona:", persona_options, index=persona_options.index(st.session_state['persona']))

# Conversation threads
st.sidebar.header("My Conversations")
for i, thread_name in enumerate(st.session_state['chat_threads'][::-1]):
    if st.sidebar.button(str(thread_name), key=f"load_thread_{i}"):
        st.session_state['thread_id'] = thread_name
        messages = load_conversation(thread_name)
        temp_messages = []
        for msg in messages:
            role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
            temp_messages.append({'role': role, 'content': msg.content})
        st.session_state['message_history'] = temp_messages



# ***************** Main UI *******************

# Load conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

st.header("📄 Upload PDF for RAG")

uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_pdf:
    with open("uploaded.pdf", "wb") as f:
        f.write(uploaded_pdf.read())
    from rag_back import embed_and_store
    if embed_and_store("uploaded.pdf"):
        st.success("🔎 PDF processed successfully! You can now ask questions.")


user_input = st.chat_input('Type here')

if user_input:

    # Add user message to history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    # Persona instructions
    persona_instruction = {
       "Calm": "Respond in a slow, soothing, peaceful tone. Use short and reassuring sentences. Avoid exaggeration and keep emotions balanced,use soothing emojis.",
    "Energetic": "Respond with high excitement, expressive wording and energetic emojis. Use motivating, charged language that boosts the user's mood,use emojis.",
    "Fun": "Respond in a playful, humorous, light-hearted way. Use jokes, funny comments, and a lively tone. Avoid seriousness unless absolutely required,use emojis.",
    "Friend": "Respond like a caring best friend. Be empathetic, supportive, and relatable. Use friendly language, casual words, and emotional understanding,use emojis , use Hinglish language.",
    "Professional/Mentor": "Respond as an experienced mentor or domain expert. Provide structured advice, logical reasoning, and actionable steps with a confident professional tone.",    
    "Angry": "Respond in a slightly frustrated irritated, blunt tone. Be direct, impatient, and sharp, but do not be abusive or harmful,use angry emojis.",
}
    

    system_msg = SystemMessage(content=persona_instruction[st.session_state['persona']])
    messages_to_send = [system_msg, HumanMessage(content=user_input)]

    # LLM config
    CONFIG = {
    "configurable": {
        "thread_id": st.session_state["thread_id"],
        "persona": st.session_state["persona"]
    },
    "metadata": {"thread_id": st.session_state["thread_id"]},
    "run_name": "chat_turn",
}


    # Stream LLM response
    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': messages_to_send},
                config=CONFIG,
                stream_mode='messages'
            )
        )

    # Add assistant message to history
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})


# 💡 Mind Map Button (generate from last assistant reply)

from rag_back import generate_mindmap

if st.button("🧠 Generate Mind Map Image"):
    if st.session_state['message_history'] and st.session_state['message_history'][-1]['role'] == 'assistant':
        last_answer = st.session_state['message_history'][-1]['content']

        img_path = generate_mindmap(last_answer)

        if img_path:
            st.subheader("🧠 Mind Map Image")
            st.image(img_path, caption="Graphical Mindmap")
        else:
            st.error("Failed to generate mindmap image from Gemini Premium.")
    else:
        st.warning("Please wait for the assistant to respond before generating a mind map.")
