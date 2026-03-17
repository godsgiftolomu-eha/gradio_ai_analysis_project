"""
rag_agent.py — LangGraph RAG Agent with Groq
=============================================
Implements a Retrieval-Augmented Generation (RAG) agent that lets users
ask natural-language questions about the product catalogue.

Architecture
------------
                      ┌─────────────────────────────────────┐
  User question  ───▶ │  LangGraph StateGraph (ReAct loop)  │ ───▶  Answer
                      │                                      │
                      │   ┌──────────┐     ┌─────────────┐  │
                      │   │  agent   │────▶│    tools    │  │
                      │   │  (Groq)  │◀────│  (FAISS)    │  │
                      │   └──────────┘     └─────────────┘  │
                      │         │                            │
                      │       END (no more tool calls)       │
                      └─────────────────────────────────────┘

Key components
--------------
• FAISS vector store  — 1 000 product documents, embedded with
                        'all-MiniLM-L6-v2' (HuggingFace)
• Groq LLM            — 'llama-3.3-70b-versatile' for fast, high-quality chat
• LangGraph           — orchestrates the agent loop with MemorySaver for
                        multi-turn conversation memory per thread_id
• search_products()   — the only tool; performs k-NN retrieval against FAISS

Usage
-----
    from rag_agent import initialize_rag, chat_with_agent
    agent_app, _ = initialize_rag("products_rag_subset.csv")
    reply = chat_with_agent(agent_app, "What laptops are in stock?")
"""

import warnings
warnings.filterwarnings("ignore")

from typing import Annotated, List, TypedDict

import pandas as pd
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from config import GROQ_API_KEY, GROQ_MODEL, EMBEDDING_MODEL, TOP_K_RETRIEVAL

# ─────────────────────────── System Prompt ───────────────────────────────────
_SYSTEM_PROMPT = """You are a knowledgeable product information assistant with access \
to a database of 1 000 products.

You can help users:
• Find products by name, category, brand, colour, size, or price range
• Report availability status: in_stock | limited_stock | backorder |
  pre_order | out_of_stock | discontinued
• Compare prices and highlight deals
• Summarise category or brand statistics

Rules:
1. ALWAYS use the search_products tool to look up information before answering —
   do not rely on general knowledge for specific product details.
2. Be precise: quote actual prices, availability labels, and brand names from results.
3. If a search returns nothing, say so clearly and suggest a rephrased query.
4. Keep responses concise and well-structured (use bullet points where helpful).
"""


# ═════════════════════════════════════════════════════════════════════════════
# 1. LANGGRAPH STATE DEFINITION
# ═════════════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    """
    Immutable state passed between LangGraph nodes.

    messages : accumulated conversation history.
               ``add_messages`` is a LangGraph reducer that appends new
               messages rather than replacing the list — enabling multi-turn
               conversation without manual history management.
    """
    messages: Annotated[List[BaseMessage], add_messages]


# ═════════════════════════════════════════════════════════════════════════════
# 2. VECTOR STORE BUILDER
# ═════════════════════════════════════════════════════════════════════════════

def build_knowledge_base(csv_path: str) -> FAISS:
    """
    Load the PII-free product CSV and create a FAISS vector store.

    Each product row is serialised into a rich multi-line text document so
    that semantic search can match on any attribute combination.

    Embedding model
    ---------------
    ``all-MiniLM-L6-v2`` (~80 MB, runs on CPU) produces 384-dimensional
    dense embeddings.  Normalised vectors are used so cosine similarity
    equals dot-product — the default for FAISS IndexFlatIP.

    Parameters
    ----------
    csv_path : path to the RAG subset CSV (EAN + Internal ID already removed)

    Returns
    -------
    FAISS vector store ready for as_retriever()
    """
    print(f"[RAG] Loading product data from: {csv_path}")
    df = pd.read_csv(csv_path)

    # ── Build LangChain Document objects ─────────────────────────────────
    documents: List[Document] = []
    for _, row in df.iterrows():
        # Multi-field text gives the retriever rich context to match on
        content = (
            f"Product Name: {row['Name']}\n"
            f"Brand: {row['Brand']}\n"
            f"Category: {row['Category']}\n"
            f"Price: ${row['Price']} USD\n"
            f"Stock: {row['Stock']} units available\n"
            f"Availability Status: {row['Availability']}\n"
            f"Color: {row['Color']}\n"
            f"Size: {row['Size']}\n"
            f"Description: {row['Description']}"
        )
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "name":         str(row["Name"]),
                    "brand":        str(row["Brand"]),
                    "category":     str(row["Category"]),
                    "price":        float(row["Price"]),
                    "availability": str(row["Availability"]),
                },
            )
        )

    print(f"[RAG] Embedding {len(documents)} product documents ...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vector_store = FAISS.from_documents(documents, embeddings)
    print("[RAG] FAISS knowledge base built.")
    return vector_store


# ═════════════════════════════════════════════════════════════════════════════
# 3. LANGGRAPH AGENT FACTORY
# ═════════════════════════════════════════════════════════════════════════════

def create_rag_agent(vector_store: FAISS):
    """
    Assemble a LangGraph ReAct agent backed by the supplied FAISS store.

    Graph topology
    --------------
    entry_point ──▶ agent_node
                       │
            ┌──────────┴──────────┐
         tool_calls?          no tool calls
            │                      │
            ▼                      ▼
        tools_node               END
            │
            └──────────▶ agent_node  (loop until no more tool calls)

    Parameters
    ----------
    vector_store : FAISS vector store returned by build_knowledge_base()

    Returns
    -------
    Compiled LangGraph application with MemorySaver checkpointer
    (enables multi-turn conversations per unique thread_id)
    """

    # ── Retriever ─────────────────────────────────────────────────────────
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RETRIEVAL},
    )

    # ── Tool: search_products ─────────────────────────────────────────────
    @tool
    def search_products(query: str) -> str:
        """
        Search the product database using a natural-language query.

        Examples of good queries
        ------------------------
        • "red running shoes under $200"
        • "kitchen appliances that are in stock"
        • "smartwatches from premium brands"
        • "products with limited stock in the fitness category"

        Returns formatted information about the top matching products.
        """
        docs = retriever.invoke(query)
        if not docs:
            return "No products matched your query. Try different keywords."

        results: List[str] = []
        for i, doc in enumerate(docs, start=1):
            results.append(f"【Result {i}】\n{doc.page_content}")

        separator = "\n\n" + "─" * 50 + "\n\n"
        return separator.join(results)

    tools = [search_products]

    # ── Groq LLM with tool binding ────────────────────────────────────────
    llm = ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.1,        # low temperature → factual, consistent answers
        max_tokens=2048,
    )
    llm_with_tools = llm.bind_tools(tools)

    # ── Agent node ────────────────────────────────────────────────────────
    def agent_node(state: AgentState) -> dict:
        """
        Core reasoning step: call the LLM (optionally requesting a tool).

        The system prompt is prepended on every invocation so the LLM always
        has its instructions regardless of how far back in history they appear.
        """
        messages = list(state["messages"])

        # Inject system prompt if the conversation is just starting
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=_SYSTEM_PROMPT)] + messages

        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # ── Build the StateGraph ─────────────────────────────────────────────
    memory = MemorySaver()   # in-memory checkpointer (per thread_id key)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))

    graph.set_entry_point("agent")

    # tools_condition returns "tools" when the LLM emitted tool calls,
    # or END when it produced a plain text response → stops the loop
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")    # after tool execution, re-enter agent

    compiled = graph.compile(checkpointer=memory)
    print("[RAG] LangGraph agent compiled.")
    return compiled


# ═════════════════════════════════════════════════════════════════════════════
# 4. CHAT INTERFACE
# ═════════════════════════════════════════════════════════════════════════════

def chat_with_agent(
    agent_app,
    user_message: str,
    thread_id: str = "default-session",
) -> str:
    """
    Send a single user message to the agent and return the AI reply.

    The MemorySaver checkpointer stores conversation history keyed by
    ``thread_id``, so passing the same ID across calls gives the agent
    full multi-turn memory within that session.

    Parameters
    ----------
    agent_app    : compiled LangGraph app from create_rag_agent()
    user_message : the user's question
    thread_id    : unique identifier for the session/conversation

    Returns
    -------
    str — the agent's final text response
    """
    config = {"configurable": {"thread_id": thread_id}}

    result = agent_app.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )

    # The last message in the state is always the final AI response
    final_message = result["messages"][-1]
    return str(final_message.content)


# ═════════════════════════════════════════════════════════════════════════════
# 5. ONE-STEP INITIALISATION (called once at app startup)
# ═════════════════════════════════════════════════════════════════════════════

def initialize_rag(csv_path: str) -> tuple:
    """
    Build the knowledge base and compile the agent in one call.

    Called once when the Gradio app starts.  Both the agent and the
    vector store are returned so the Gradio layer can re-use them.

    Returns
    -------
    (agent_app, vector_store)
    """
    vector_store = build_knowledge_base(csv_path)
    agent_app    = create_rag_agent(vector_store)
    return agent_app, vector_store
