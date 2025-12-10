from dotenv import load_dotenv
load_dotenv()
import os
print("Loaded keys:")
print("LANGCHAIN_API_KEY =", os.getenv("LANGCHAIN_API_KEY"))
print("LANGCHAIN_PROJECT =", os.getenv("LANGCHAIN_PROJECT"))
print("LANGCHAIN_TRACING_V2 =", os.getenv("LANGCHAIN_TRACING_V2"))


from langchain_core.tracers.langchain import LangChainTracer
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
import sqlite3
from langsmith import Client
import os
client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))

# ------------------------ RAG Setup (Single PDF) ------------------------
import fitz  # pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


PDF_FOLDER = "pdf_vectors"
os.makedirs(PDF_FOLDER, exist_ok=True)
VECTOR_PATH = os.path.join(PDF_FOLDER, "pdf.index")
EMBEDDER_PATH = os.path.join(PDF_FOLDER, "texts.npy")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def extract_pdf_text(pdf_file_path):
    """Extract text from PDF using PyMuPDF"""
    doc = fitz.open(pdf_file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def embed_and_store(pdf_file):
    """Create embeddings + store FAISS index"""
    text = extract_pdf_text(pdf_file)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_text(text)

    embeddings = embed_model.encode(chunks)
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings, dtype="float32"))

    faiss.write_index(index, VECTOR_PATH)
    np.save(EMBEDDER_PATH, np.array(chunks))
    return True

def retrieve_context(query):
    """Search FAISS + return matched chunk"""
    if not os.path.exists(VECTOR_PATH):
        return ""   # No PDF uploaded yet → normal chatbot

    index = faiss.read_index(VECTOR_PATH)
    chunks = np.load(EMBEDDER_PATH, allow_pickle=True)
    q_emb = embed_model.encode([query])
    D, I = index.search(np.array(q_emb, dtype="float32"), k=3)
    selected = [chunks[i] for i in I[0] if i < len(chunks)]
    return "\n\n".join(selected)



  

# ------------------------ LLM Setup ------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
        
    google_api_key=""   
)

# ------------------------ Chat State ------------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# ------------------------ Chat Node ------------------------
def chat_node(state: ChatState, config: dict = None):
    messages = state["messages"]
    persona_instruction = ""

    # Persona support
    if config and 'persona' in config.get('configurable', {}):
        persona = config['configurable']['persona']
        persona_map = {
           "Calm": "Respond in a slow, soothing, peaceful tone. Use short and reassuring sentences. Avoid exaggeration and keep emotions balanced,use soothing emojis.",
    "Energetic": "Respond with high excitement, expressive wording and energetic emojis. Use motivating, charged language that boosts the user's mood,use emojis.",
    "Fun": "Respond in a playful, humorous, light-hearted way. Use jokes, funny comments, and a lively tone. Avoid seriousness unless absolutely required,use emojis.",
    "Friend": "Respond like a caring best friend. Be empathetic, supportive, and relatable. Use friendly language, casual words, and emotional understanding,use emojis.",
    "Professional/Mentor": "Respond as an experienced mentor or domain expert. Provide structured advice, logical reasoning, and actionable steps with a confident professional tone.",    
    "Angry": "Respond in a slightly frustrated irritated, blunt tone. Be direct, impatient, and sharp, but do not be abusive or harmful,use angry emojis.",
}
        persona_instruction = persona_map.get(persona, "")

    # ---- RAG Injection ----
    user_msg = messages[-1].content
    retrieved = retrieve_context(user_msg)
    system_rag = f"Use this data if relevant:\n\n{retrieved}" if retrieved else ""

    # Final system message
    final_system_msg = persona_instruction + "\n" + system_rag

    messages_to_send = [SystemMessage(content=final_system_msg)] + messages
    response = llm.invoke(messages_to_send)


    return {"messages": state["messages"] + [response]}


# ------------------------ Database Setup ------------------------
conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# ------------------------ Workflow ------------------------
workflow = StateGraph(ChatState)
workflow.add_node("chat_node", chat_node)
workflow.add_edge(START, "chat_node")
workflow.add_edge("chat_node", END)
chatbot = workflow.compile(checkpointer=checkpointer)

# ------------------------ Utility Functions ------------------------
def retrieve_all_threads():
    """
    Return only top 10 most recent thread_ids from checkpointer.
    """
    threads = []

    for checkpoint in checkpointer.list(None):
        cfg = checkpoint.config.get('configurable', {})
        if 'thread_id' in cfg:
            thread_id = cfg['thread_id']
            timestamp = getattr(checkpoint, 'created_at', 0)
            threads.append((thread_id, timestamp))

    # Sort by most recent & return top 10 only
    threads_sorted = sorted(threads, key=lambda x: x[1], reverse=True)
    return [t[0] for t in threads_sorted][:10]  # LIMIT TO 10



def generate_mindmap(text: str):
    """
    Create a mindmap PNG using Graphviz.
    """
    import re, uuid
    from graphviz import Digraph

    # Clean and split text
    text = text.replace("\n", " ").strip()
    parts = re.split(r'[.;:]', text)
    parts = [p.strip() for p in parts if len(p.strip()) > 3]

    # Graphviz Mindmap
    graph = Digraph(comment='Mindmap')
    graph.attr(rankdir='LR', nodesep='0.5', fontsize='10')

    # Root node
    root_name = "Query_Response"
    graph.node(root_name, "Query Response", shape="ellipse", style="filled", color="#84c1ff")

    # Add branches
    for idx, p in enumerate(parts):
        node_id = f"node_{idx}"
        graph.node(node_id, p, shape="box", style="rounded,filled", fillcolor="#f9f9a5")
        graph.edge(root_name, node_id)

    # Save image
    file_name = f"mindmap_{uuid.uuid4()}.png"
    out_path = graph.render(filename=file_name, format="png", cleanup=True)

    return out_path




