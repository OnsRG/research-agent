"""
Download a focused set of LLM-agent / RAG papers from arXiv into data/.

Run from the project root:  
    python scripts/download_papers.py

Some famous papers are LEFT OUT on purpose (see HELD_OUT). Use them to write
hard "unanswerable" questions in Phase 4: they sound close to the topic, but
their answers are not in your corpus. 
"""
import time
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PAPERS = {
    # --- Core agents / RAG ---
    "2210.03629": "react",                     # ReAct: reasoning + acting
    "2302.04761": "toolformer",                # Toolformer: LMs teach themselves to use tools
    "2005.11401": "rag_lewis",                 # Original RAG paper
    "2310.11511": "self_rag",                  # Self-RAG
    "2401.15884": "corrective_rag",            # Corrective RAG (CRAG)
    "2403.14403": "adaptive_rag",              # Adaptive-RAG
    "2307.03172": "lost_in_the_middle",        # Lost in the Middle (long context)
    "2304.03442": "generative_agents",         # Generative Agents (memory, reflection)
    "2310.08560": "memgpt",                    # MemGPT (agent memory)
    "2308.08155": "autogen",                   # AutoGen (multi-agent)
    "2308.00352": "metagpt",                   # MetaGPT (multi-agent)
    "2303.17580": "hugginggpt",                # HuggingGPT (planning + tools)
    "2305.10601": "tree_of_thoughts",          # Tree of Thoughts
    "2305.04091": "plan_and_solve",            # Plan-and-Solve prompting
    "2307.16789": "toolllm",                   # ToolLLM
    "2308.03688": "agentbench",                # AgentBench (evaluation)
    "2308.11432": "survey_llm_agents",         # Survey on LLM-based autonomous agents

    # --- MCP (Model Context Protocol) ---
    "2503.23278": "mcp_landscape_security",    # MCP: landscape, security threats, future directions

    # --- Agent evaluation ---
    "2406.12045": "tau_bench",                 # tau-bench: tool-agent-user interaction, reliability
    "2311.12983": "gaia",                      # GAIA: general AI assistants benchmark
    "2310.06770": "swe_bench",                 # SWE-bench: real-world software tasks
    "2503.16416": "survey_agent_evaluation",   # Survey on evaluation of LLM-based agents

    # --- Agentic RAG ---
    "2501.09136": "agentic_rag_survey",        # Agentic RAG: survey
    "2503.09516": "search_r1",                 # Search-R1: RL for iterative search
    "2212.10509": "ircot",                     # IRCoT: interleaved retrieval + reasoning

    # --- RAG evaluation ---
    "2309.15217": "ragas",                     # RAGAS: faithfulness, answer relevance, context quality
    "2311.09476": "ares",                      # ARES: automated RAG evaluation
    "2408.08067": "ragchecker",                # RAGChecker: fine-grained RAG diagnostics
    "2405.07437": "survey_rag_evaluation",     # Evaluation of RAG: survey

    # --- Agent security ---
    "2302.12173": "indirect_prompt_injection", # Indirect prompt injection (malicious documents)
    "2403.02691": "injecagent",                # InjecAgent: injection in tool-integrated agents
    "2406.13352": "agentdojo",                 # AgentDojo: attacks/defenses for agents
    "2410.02644": "agent_security_bench",      # Agent Security Bench (ASB)
}

# Not downloaded on purpose -> material for hard unanswerable questions
HELD_OUT = {
    "2303.11366": "Reflexion",
    "2305.16291": "Voyager",
    "2305.15334": "Gorilla",
}


def download(url: str, target: Path, retries: int = 3) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "research-agent-student-project"})
    tmp = target.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                tmp.write_bytes(response.read())
            tmp.rename(target)  # only becomes .pdf when fully downloaded
            return
        except Exception as error:
            print(f"  retry {attempt}/{retries}: {error}")
            time.sleep(5)
    raise RuntimeError(f"failed after {retries} attempts")


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for arxiv_id, name in PAPERS.items():
        target = DATA_DIR / f"{name}_{arxiv_id}.pdf"
        if target.exists():
            print(f"skip  {target.name} (already downloaded)")
            continue
        try:
            download(f"https://arxiv.org/pdf/{arxiv_id}", target)
            print(f"ok    {target.name}")
        except Exception as error:
            print(f"FAIL  {arxiv_id} ({name}): {error}")
        time.sleep(3)  # be polite: arXiv asks for slow automated downloads

    print(f"\nHeld out on purpose (for unanswerable questions): {', '.join(HELD_OUT.values())}")

if __name__ == "__main__":
    main()