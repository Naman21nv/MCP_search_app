"""
================================================================================
ARXIV RESEARCH ASSISTANT AGENT (ReAct ARCHITECTURE)
================================================================================
Architecture Overview:
This script implements a production-grade ReAct (Reasoning + Acting) Agent pattern.
It bridges a generative Large Language Model (hosted via OpenRouter) with deterministic,
external tools (arXiv search & local filesystem extraction).

Core Engineering Components:
1. Deterministic Tool Layer: Pure Python functions handling network I/O, disk persistence,
   and error-tolerant serialization.
2. JSON Schema Contracts: OpenAPI/JSON-Schema specifications that inform the LLM's
   attention heads how and when to invoke each tool.
3. Provider-Agnostic LLM Client: OpenAI SDK configured to target OpenRouter's unified endpoint.
4. Agent State Machine: Manages conversational context, tool execution dispatch,
   and multi-turn inference synthesis.
================================================================================
"""

import os
import json
from typing import List, Dict, Any
import arxiv
from dotenv import load_dotenv
from openai import OpenAI

# ------------------------------------------------------------------------------
# 1. ENVIRONMENT & CONFIGURATION
# ------------------------------------------------------------------------------
# Load environment variables (.env) into the runtime environment.
# Keeping secrets (API keys) decoupled from code is a non-negotiable Twelve-Factor standard.
load_dotenv()

# Base directory for storing localized arXiv research paper metadata.
# Acts as a write-through disk cache to avoid redundant API calls and rate-limiting.
PAPER_DIR = "papers"


# ------------------------------------------------------------------------------
# 2. DETERMINISTIC TOOL DEFINITIONS
# ------------------------------------------------------------------------------
def search_papers(topic: str, max_results: int = 5) -> List[str]:
    """
    Tool: search_papers
    Purpose: Queries the public arXiv API for academic papers matching a topic,
             persists the structured metadata to disk, and returns paper IDs.
    
    Senior Engineer Note on Architecture:
    - LLMs cannot access the live internet on their own. This tool provides deterministic
      live information retrieval.
    - Uses a Read-Modify-Write pattern: If you previously searched for "Machine Learning",
      new results are merged into the existing cache rather than overwriting historical data.
    """
    # 1. Initialize the official arXiv client (handles HTTP rate limits & pagination)
    client = arxiv.Client()

    # 2. Configure the search query parameters
    search = arxiv.Search(
        query=topic,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )
    
    # 3. Execute search: results() returns a lazy generator yielding Result objects
    papers = client.results(search)

    # 4. Partition cache folders by sanitized topic name (e.g., 'deep_learning')
    sanitized_topic = topic.lower().replace(" ", "_")
    path = os.path.join(PAPER_DIR, sanitized_topic)
    os.makedirs(path, exist_ok=True)
    file_path = os.path.join(path, "papers_info.json")

    # 5. Read-Modify-Write: Load existing cached metadata if available
    try:
        with open(file_path, "r", encoding="utf-8") as json_file:
            papers_info = json.load(json_file)
    except (FileNotFoundError, json.JSONDecodeError):
        papers_info = {}

    # 6. Normalize and extract only the domain fields we care about
    paper_ids: List[str] = []
    for paper in papers:
        short_id = paper.get_short_id()
        paper_ids.append(short_id)
        papers_info[short_id] = {
            "title": paper.title,
            "authors": [author.name for author in paper.authors],
            "summary": paper.summary,
            "pdf_url": paper.pdf_url,
            "published": str(paper.published.date())
        }

    # 7. Persist updated dictionary to disk with pretty-printing for human inspection
    with open(file_path, "w", encoding="utf-8") as json_file:
        json.dump(papers_info, json_file, indent=2)

    print(f"[Tool Execution] search_papers: Saved {len(paper_ids)} papers to {file_path}")
    
    # Return minimal identifier list to the LLM to conserve context window tokens
    return paper_ids


def extract_info(paper_id: str) -> str:
    """
    Tool: extract_info
    Purpose: Traverses local cache directories to locate and return the full
             metadata (title, authors, abstract, PDF link) of a given arXiv paper ID.
    
    Senior Engineer Note on Architecture:
    - Demonstrates localized RAG (Retrieval-Augmented Generation) without vector database overhead.
    - If the user asks "tell me more about paper X", this tool fetches the detailed abstract
      which the LLM then synthesizes into a readable briefing.
    """
    if not os.path.exists(PAPER_DIR):
        return f"Error: No paper repository found. Please search for papers first."

    # Search through all topic partition subdirectories
    for topic_folder in os.listdir(PAPER_DIR):
        topic_path = os.path.join(PAPER_DIR, topic_folder)
        if os.path.isdir(topic_path):
            file_path = os.path.join(topic_path, "papers_info.json")
            if os.path.isfile(file_path):
                try:
                    with open(file_path, "r", encoding="utf-8") as json_file:
                        papers_info = json.load(json_file)
                        if paper_id in papers_info:
                            print(f"[Tool Execution] extract_info: Cache hit for {paper_id} in {topic_folder}")
                            return json.dumps(papers_info[paper_id], indent=2)
                except (FileNotFoundError, json.JSONDecodeError):
                    continue

    print(f"[Tool Execution] extract_info: Cache miss for {paper_id}")
    return f"There's no saved information related to paper {paper_id}."


# ------------------------------------------------------------------------------
# 3. LLM CLIENT INITIALIZATION & CONFIGURATION
# ------------------------------------------------------------------------------
# OpenRouter acts as a unified proxy supporting the standard OpenAI API specification.
# This architecture allows zero-code-change switching between Anthropic, Meta, Google, or NVIDIA models.
api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("open_router_api_key")
base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# High-parameter free model with verified native function-calling support
model = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY is missing. Please populate your .env file.")

client = OpenAI(
    base_url=base_url,
    api_key=api_key,
)


# ------------------------------------------------------------------------------
# 4. JSON SCHEMA CONTRACTS (TOOL SPECIFICATIONS)
# ------------------------------------------------------------------------------
# In the OpenAI/OpenRouter tool-calling standard, schemas are passed to the model
# during the request. The model's fine-tuned weights evaluate the user query against
# these schema descriptions to determine which function to trigger and what arguments to formulate.
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_papers",
            "description": "Searches the official arXiv scientific database for preprints and scholarly papers on a given topic. Saves results locally and returns paper IDs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The scientific topic or research keywords to query (e.g. 'Transformer Architecture', 'Quantum Computing')."
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "The maximum number of papers to retrieve (default is 5).",
                        "default": 5
                    }
                },
                "required": ["topic"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "extract_info",
            "description": "Retrieves saved metadata, full abstract, authors, and PDF URL for a specific arXiv paper ID from the local paper store.",
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "The exact arXiv paper identifier (e.g. '1706.03762v7' or '2207.05241v1')."
                    }
                },
                "required": ["paper_id"]
            }
        }
    }
]

# Dispatch dictionary: maps LLM tool name strings directly to executable Python callable pointers.
# Security best practice: Prevents arbitrary code execution by strictly restricting execution to this whitelist.
available_tools = {
    "search_papers": search_papers,
    "extract_info": extract_info
}

# Alias dictionary to defend against LLM naming variations / hallucinations
TOOL_ALIASES = {
    "search_papers": "search_papers",
    "search": "search_papers",
    "search_arxiv": "search_papers",
    "arxiv_search": "search_papers",
    "arxiv": "search_papers",
    "extract_info": "extract_info",
    "extract": "extract_info",
    "extract_paper": "extract_info",
    "get_paper_info": "extract_info",
    "paper_info": "extract_info",
}

def execute_tool(tool_name: str, tool_args: dict) -> str:
    """
    Safely dispatches tool execution. Normalizes tool names and handles aliases
    so the agent never fails on minor LLM naming variations or 'unable to find tool' issues.
    """
    # 1. Normalize tool name: strip whitespace, lowercase, remove 'functions.' prefix
    cleaned_name = tool_name.strip().replace("functions.", "")
    target_tool = TOOL_ALIASES.get(cleaned_name.lower(), cleaned_name)
    
    # 2. Look up callable
    tool_fn = available_tools.get(target_tool)
    if not tool_fn:
        available_names = ", ".join(list(available_tools.keys()))
        return f"Error: Tool '{tool_name}' not found. Available tools are: {available_names}"
    
    # 3. Parse arguments if passed as JSON string
    if isinstance(tool_args, str):
        try:
            tool_args = json.loads(tool_args)
        except json.JSONDecodeError:
            tool_args = {}

    # 4. Safe invocation
    try:
        result = tool_fn(**tool_args)
        if isinstance(result, (dict, list)):
            return json.dumps(result, indent=2)
        return str(result)
    except Exception as e:
        return f"Error executing tool '{target_tool}' with args {tool_args}: {str(e)}"


# ------------------------------------------------------------------------------
# 5. AGENT EXECUTION LOOP (THE ReAct STATE MACHINE)
# ------------------------------------------------------------------------------
def run_agent(user_query: str) -> str:
    """
    Executes a complete 2-phase ReAct agent loop:
    
    Phase 1 (Reasoning & Planning):
      The user query is sent to the LLM along with available tool schemas.
      The model decides whether it can answer directly or if it requires tool assistance.
    
    Phase 2 (Action Execution):
      If tool calls are requested, the agent invokes the corresponding Python function,
      captures the output, and appends it to the conversation history as a 'tool' role message.
      
    Phase 3 (Synthesis & Grounding):
      The conversation history (containing user prompt, model tool call, and tool output)
      is sent back to the model. The model synthesizes the real data into a coherent final answer.
    """
    # Initialize message history with system instructions that constrain persona and tool routing
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert AI research assistant. You have access to tools for querying arXiv papers. "
                "When a user asks to find, search, or recommend papers, ALWAYS invoke the search_papers tool. "
                "When a user asks for specific details, abstracts, or links for a paper ID, invoke extract_info. "
                "Synthesize your final responses clearly and cite the paper IDs and authors accurately."
            )
        },
        {
            "role": "user",
            "content": user_query
        }
    ]
    
    print("\n" + "=" * 60)
    print(f"USER QUERY: {user_query}")
    print("=" * 60)
    
    # --------------------------------------------------------------------------
    # Step A: First Inference Pass (LLM decides whether to call tools)
    # --------------------------------------------------------------------------
    print("[Agent State] Phase 1: Planning and tool selection...")
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="auto"  # 'auto' allows the model to decide between tool execution or direct text
    )
    
    response_msg = response.choices[0].message
    messages.append(response_msg)  # Preserve the assistant's thought process / tool intent in history
    
    # --------------------------------------------------------------------------
    # Step B: Check for Tool Calls
    # --------------------------------------------------------------------------
    if not response_msg.tool_calls:
        # The model answered directly without needing external tools
        print("[Agent State] Model responded directly without tools.")
        print("\nFINAL ASSISTANT ANSWER:\n" + "-" * 40)
        print(response_msg.content)
        return response_msg.content

    # --------------------------------------------------------------------------
    # Step C: Deterministic Execution Phase
    # --------------------------------------------------------------------------
    print(f"[Agent State] Phase 2: Executing {len(response_msg.tool_calls)} tool call(s)...")
    for tool_call in response_msg.tool_calls:
        function_name = tool_call.function.name
        
        # Deserialize JSON arguments generated by the LLM
        function_args = json.loads(tool_call.function.arguments)
        print(f"  -> Dispatched: {function_name}({function_args})")
        
        # Safe dispatch via normalized dispatcher
        tool_output = execute_tool(function_name, function_args)
            
        # Format the observation according to the OpenAI tool specification:
        # - role: "tool"
        # - tool_call_id: must match the unique ID from response_msg.tool_calls
        # - name: the function that was executed
        # - content: the stringified result of the tool
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": function_name,
            "content": json.dumps(tool_output) if not isinstance(tool_output, str) else tool_output
        })

    # --------------------------------------------------------------------------
    # Step D: Second Inference Pass (Synthesis Phase)
    # --------------------------------------------------------------------------
    print("[Agent State] Phase 3: Synthesizing tool outputs into final answer...")
    second_response = client.chat.completions.create(
        model=model,
        messages=messages
    )
    
    final_answer = second_response.choices[0].message.content
    print("\nFINAL ASSISTANT ANSWER:\n" + "-" * 40)
    print(final_answer)
    return final_answer


# Alias for compatibility with notebook naming conventions
process_query = run_agent


# ------------------------------------------------------------------------------
# 6. SCRIPT ENTRYPOINT
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # Test query demonstrating automated tool routing and multi-step synthesis
    run_agent("Find 2 papers about Deep Learning.")
