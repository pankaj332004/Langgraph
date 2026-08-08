# import os
# from typing import TypedDict, Annotated
# from langgraph.graph.message import add_messages
# from langgraph.graph import StateGraph, START, END
# from langchain_groq import ChatGroq
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from dotenv import load_dotenv

# load_dotenv()

# # Step 1- building the RAG Retievier
# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# def build_retriver(pdf_path : str) :
#     loader = PyPDFLoader(pdf_path)
#     document = loader.load()

#     splitter = RecursiveCharacterTextSplitter(chunk_size = 800,
#                                                chunk_overlap=100)


#     chunks = splitter.split_documents(document)

#     vectorstore = FAISS.from_documents(chunks,embeddings)

#     return vectorstore.as_retriever(search_kwargs = {"k":4})

# academic_retriever = build_retriver("academics_handbookIIMT.pdf")
# fee_retriever = build_retriver("fee_structureIIMT.pdf")

# llm = ChatGroq(model="llama-3.3-70b-versatile",temperature=0.4)

# #step 2 :- state

# class State(TypedDict):
#     programme : str
#     messages : Annotated[list,add_messages]
#     query_type : str
#     retrieved_context : str

# #step 3 :- Nodes generation


# def classifier_node(state : State)->dict:
#     """Look at the latest user message and decide which path to take."""

#     last_message = state['messages'][-1].content

#     prompt = (
#         "Classify the following student query into exactly one category: "
#         "'academic','fee', or 'general'.\n\n"
#         "Use 'academic' for questions about attendence, exams, grading, credits,"
#         "promotion, course structure, summer training, or degree requirements.\n"
#         "Use 'fee' for question about tution, payment, refund, late charges, "
#         "scholarships, or any money-related topic.\n"
#         "Use 'general' for greetings, casual talk, or anything not related to  "
#         "the college rule or fee.\n\n"
#         f"Query: {last_message}\n\n"
#         "Return only one word : academic, fee, or general."
#     )

#     response = llm.invoke(prompt)
#     category = response.content.strip().lower()

#     if "academic" in category:
#         category = "academic"
#     elif "fee" in category:
#         category = "fee"
#     else:
#         category = "general"


#     return {"query_type": category}

# def academic_rag_node(state: State)-> dict:
#     """Retrieves relevant chunks from the academics handbookIIMT PDF."""
#     query = state["messages"][-1].content
#     docs = academic_retriever.invoke(query)
#     context = "\n\n".join([doc.page_content for doc in docs])
#     return {"retrieved_context" : context}

# def fee_rag_node(state: State)-> dict:
#     """Retrieves relevant chunks from the fee structureIIMT PDF."""
#     query = state["messages"][-1].content
#     docs = fee_retriever.invoke(query)
#     context = "\n\n".join([doc.page_content for doc in docs])
#     return {"retrieved_context" : context}

# def general_node(state: State)-> dict:
#     """Answer directly using the LLM's own knowledge, no retrieval needed."""
#     return {"retrieved_context":"NO_RETRIEVAL_NEEDED"}

# def reponse_node(state: State)-> dict:
#     """Generates the final answer, personalized using the student's programme."""
#     query = state["messages"][-1].content
#     programme = state.get("programme","Unknown")
#     context = state["retrieved_context"]

#     if context == "NO_RETRIEVAL_NEEDED":
#         prompt = (
#             f"You are friendly college assitant talking to a {programme} student."
#             f"Answer this question using your own general knowledge:\n\n{query}"
#         )
#     else:
#         prompt =(
#             f"You are a college assistant helping a {programme} student." 
#             f"Use the following context from the official college documents to answer"
#             f"the question accurately. If the context mentions specific figures for "
#             f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
#             f"Context:\n{context}\n\n"
#             f"Question: {query}\n\n"
#             f"Give a clear, friendly, and precise answer."  
#         )

#     response = llm.invoke(prompt)
#     return {"messages": [("ai", response.content.strip())]}

# # step -4:- router function

# def route_query(state:State):
#     if state['query_type']=='academic':
#         return "academic_rag"
#     elif state["query_type"]=="fee":
#         return "fee_rag"
#     else:
#         return "general"


# #step 5 - Building the graph

# graph = StateGraph(State)

# graph.add_node("classifier",classifier_node)
# graph.add_node("academic_rag",academic_rag_node)
# graph.add_node("fee_rag",fee_rag_node)
# graph.add_node("general",general_node)
# graph.add_node("response",reponse_node)

# # edges
# graph.add_edge(START,"classifier")
# graph.add_conditional_edges(
#     "classifier",route_query
# )
# graph.add_edge("academic_rag","response")
# graph.add_edge("fee_rag","response")
# graph.add_edge("general","response")
# graph.add_edge("response",END)

# # step 6- Run the code
# app = graph.compile()

# print("Welcome to the college assistent")

# print("Which programme are you in ")
# print("1. BCA")
# print("2. BBA")
# print("3. B.COM(H)")

# choice  = int(input("\n Enter 1, 2 or 3"))

# programme_map = {
#     1: "BCA",
#     2: "BBA",
#     3: "B.COM(H)"
# }
# student_programme = programme_map.get(choice,"BCA")

# print(f"\nGreat! You are set as a {student_programme} student.")

# while True:
#     user_query = input("You: ")

#     if user_query.lower() in ["exit", "quit", "bye", "close", "stop", ""]:
#         print("Chatbot closed. Goodbye!")
#         break

#     result = app.invoke({
#         "programme": student_programme,
#         "messages":  [("human", user_query)]
#     })

#     print(f"Assistant : {result['messages'][-1].content}")

import os
from typing import TypedDict, Annotated

import streamlit as st
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------
# Streamlit page config (must be the first Streamlit call)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="IIMT College Assistant",
    page_icon="🎓",
    layout="centered",
)

# ------------------------------------------------------------------
# Step 1 - building the RAG Retriever (cached so it only runs once)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embeddings model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


embeddings = get_embeddings()


@st.cache_resource(show_spinner="Indexing college documents...")
def build_retriver(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    chunks = splitter.split_documents(document)

    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore.as_retriever(search_kwargs={"k": 4})


academic_retriever = build_retriver("academics_handbookIIMT.pdf")
fee_retriever = build_retriver("fee_structureIIMT.pdf")

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.4)


# ------------------------------------------------------------------
# Step 2 - state
# ------------------------------------------------------------------
class State(TypedDict):
    programme: str
    messages: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str


# ------------------------------------------------------------------
# Step 3 - Nodes generation
# ------------------------------------------------------------------
def classifier_node(state: State) -> dict:
    """Look at the latest user message and decide which path to take."""

    last_message = state['messages'][-1].content

    prompt = (
        "Classify the following student query into exactly one category: "
        "'academic','fee', or 'general'.\n\n"
        "Use 'academic' for questions about attendence, exams, grading, credits,"
        "promotion, course structure, summer training, or degree requirements.\n"
        "Use 'fee' for question about tution, payment, refund, late charges, "
        "scholarships, or any money-related topic.\n"
        "Use 'general' for greetings, casual talk, or anything not related to  "
        "the college rule or fee.\n\n"
        f"Query: {last_message}\n\n"
        "Return only one word : academic, fee, or general."
    )

    response = llm.invoke(prompt)
    category = response.content.strip().lower()

    if "academic" in category:
        category = "academic"
    elif "fee" in category:
        category = "fee"
    else:
        category = "general"

    return {"query_type": category}


def academic_rag_node(state: State) -> dict:
    """Retrieves relevant chunks from the academics handbookIIMT PDF."""
    query = state["messages"][-1].content
    docs = academic_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}


def fee_rag_node(state: State) -> dict:
    """Retrieves relevant chunks from the fee structureIIMT PDF."""
    query = state["messages"][-1].content
    docs = fee_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}


def general_node(state: State) -> dict:
    """Answer directly using the LLM's own knowledge, no retrieval needed."""
    return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}


def reponse_node(state: State) -> dict:
    """Generates the final answer, personalized using the student's programme."""
    query = state["messages"][-1].content
    programme = state.get("programme", "Unknown")
    context = state["retrieved_context"]

    if context == "NO_RETRIEVAL_NEEDED":
        prompt = (
            f"You are friendly college assitant talking to a {programme} student."
            f"Answer this question using your own general knowledge:\n\n{query}"
        )
    else:
        prompt = (
            f"You are a college assistant helping a {programme} student."
            f"Use the following context from the official college documents to answer"
            f"the question accurately. If the context mentions specific figures for "
            f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Give a clear, friendly, and precise answer."
        )

    response = llm.invoke(prompt)
    return {"messages": [("ai", response.content.strip())]}


# ------------------------------------------------------------------
# Step 4 - router function
# ------------------------------------------------------------------
def route_query(state: State):
    if state['query_type'] == 'academic':
        return "academic_rag"
    elif state["query_type"] == "fee":
        return "fee_rag"
    else:
        return "general"


# ------------------------------------------------------------------
# Step 5 - Building the graph (cached so it's only compiled once)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def build_graph():
    graph = StateGraph(State)

    graph.add_node("classifier", classifier_node)
    graph.add_node("academic_rag", academic_rag_node)
    graph.add_node("fee_rag", fee_rag_node)
    graph.add_node("general", general_node)
    graph.add_node("response", reponse_node)

    # edges
    graph.add_edge(START, "classifier")
    graph.add_conditional_edges(
        "classifier", route_query
    )
    graph.add_edge("academic_rag", "response")
    graph.add_edge("fee_rag", "response")
    graph.add_edge("general", "response")
    graph.add_edge("response", END)

    return graph.compile()


app = build_graph()

# ------------------------------------------------------------------
# Step 6 - Streamlit UI
# ------------------------------------------------------------------

# --- small styling touch ---
st.markdown(
    """
    <style>
    .stChatMessage { border-radius: 12px; }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        background-color: #dcfce7;
        color: #15803d;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎓 IIMT College Assistant")
st.caption("Ask about academics, fees, or anything else — I'll route your question automatically.")

# --- session state defaults ---
if "programme" not in st.session_state:
    st.session_state.programme = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of ("human"/"ai", text)
if "last_query_type" not in st.session_state:
    st.session_state.last_query_type = None

# --- sidebar: programme selection + chat controls ---
with st.sidebar:
    st.header("Student Details")

    programme_choice = st.radio(
        "Which programme are you in?",
        options=["BCA", "BBA", "B.COM(H)"],
        index=None if st.session_state.programme is None
        else ["BCA", "BBA", "B.COM(H)"].index(st.session_state.programme),
    )

    if programme_choice:
        st.session_state.programme = programme_choice
        st.success(f"You're set as a **{programme_choice}** student.")

    st.divider()

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.last_query_type = None
        st.rerun()

    st.divider()
    st.caption(
        "This assistant retrieves answers from the official "
        "**academics handbook** and **fee structure** documents, "
        "or falls back to general knowledge for casual questions."
    )

# --- require programme selection before chatting ---
if not st.session_state.programme:
    st.info("👈 Please select your programme in the sidebar to start chatting.")
    st.stop()

# --- show last classified query type as a badge, if any ---
if st.session_state.last_query_type:
    st.markdown(
        f'<span class="badge">Last question routed as: {st.session_state.last_query_type.upper()}</span>',
        unsafe_allow_html=True,
    )

# --- render chat history ---
for role, text in st.session_state.chat_history:
    avatar = "🧑‍🎓" if role == "human" else "🎓"
    with st.chat_message("user" if role == "human" else "assistant", avatar=avatar):
        st.markdown(text)

# --- chat input ---
user_query = st.chat_input("Type your question here...")

if user_query:
    st.session_state.chat_history.append(("human", user_query))
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Thinking..."):
            result = app.invoke({
                "programme": st.session_state.programme,
                "messages": [("human", user_query)],
            })
            answer = result["messages"][-1].content
            st.session_state.last_query_type = result.get("query_type", None)
        st.markdown(answer)

    st.session_state.chat_history.append(("ai", answer))