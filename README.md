# github-agent

A LangGraph-based project that automates GitHub workflows using LLM agents. It authenticates to GitHub as a **GitHub App** and uses the LangChain GitHub toolkit to read releases, list pull requests, manage issues, review code, and generate release notes — all driven by a Groq-hosted model.

The repo contains **two independent entrypoints**:

| Entrypoint | Pattern | What it does |
|------------|---------|--------------|
| `src/workflow/main.py` | A simple **linear LangGraph** | Fetches the latest release + closed PRs, then generates release notes. |
| `src/agents/graph.py` | A **hierarchical multi-agent** system | A coordinator delegates tasks to four specialist subagents (docs, release notes, issues, code review). |

---

## Architecture

### 1. Linear workflow (`src/workflow/main.py`)

```
START → get_latest_release → collect_prs_commits → generate_release_notes → END
```

A `StateGraph` passes a shared `ReleaseState` (release info, PRs/commits, release notes) through three nodes. The final node asks the LLM to write Markdown release notes.

### 2. Multi-agent system (`src/agents/graph.py`)

Built on the **"agent-as-a-tool"** pattern: each specialist is a full agent, wrapped as a tool so a top-level coordinator can call it.

```
                      ┌─────────────────────────┐
   user request ────► │  github_agent (manager) │  no GitHub tools —
                      │  only 4 "call_*" tools  │  only delegates
                      └───────────┬─────────────┘
              picks ONE subagent based on tool descriptions
        ┌───────────────┬─────────┴───────────┬──────────────────┐
        ▼               ▼                      ▼                  ▼
 documentation_   release_notes_         issue_agent        code_review_
   agent             agent                                    agent
        └───────────────┴───────────┬──────────┴──────────────────┘
                                     ▼
                    GitHubToolkit (filtered per subagent)
```

Each subagent receives only the **subset of GitHub tools** it needs (see `src/agents/utils.py`), which keeps prompts small and reduces mistakes.

---

## Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** package manager
- A **[Groq API key](https://console.groq.com)**
- A **GitHub App** (App ID + private key) installed on the target repository
- *(Optional)* A **[LangSmith API key](https://smith.langchain.com)** for tracing

---

## GitHub App setup

This project authenticates as a GitHub App, **not** a personal access token. You must:

1. Create a GitHub App (GitHub → Settings → Developer settings → GitHub Apps), granting it repo permissions (contents, pull requests, issues).
2. Generate and download a **private key** (`.pem`) for the app.
3. **Install the app** on the account/repo you want it to operate on:
   `https://github.com/apps/<your-app-slug>/installations/new`

> If the app is not installed on any account, you'll get `IndexError: list index out of range` when constructing `GitHubAPIWrapper()`. The fix is to install the app.

---

## Setup

**1. Install dependencies:**

```bash
uv sync
```

**2. Create a `.env` file in the project root:**

```env
# GitHub App credentials
GITHUB_APP_ID=your_app_id
GITHUB_APP_PRIVATE_KEY=/absolute/path/to/your-app.private-key.pem
GITHUB_REPOSITORY=owner/repo

# Groq
GROQ_API_KEY=your_groq_api_key

# Optional — LangSmith tracing
LANGSMITH_API_KEY=your_langsmith_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=github-agent
```

> `GITHUB_APP_PRIVATE_KEY` may be either the path to the `.pem` file or the key contents directly.

---

## Running

### Linear release-notes workflow

`main.py` uses no relative imports, so it can be run directly:

```bash
cd src/workflow
uv run main.py
```

### Multi-agent system

`graph.py` uses **relative imports** (`from .utils import ...`), so it must be run as a **module from the project root**:

```bash
uv run python -m src.agents.graph
```

> Running `uv run src/agents/graph.py` directly will fail with
> `ImportError: attempted relative import with no known parent package`.

To change the task the multi-agent system performs, edit the `content` string in the
`if __name__ == "__main__":` block of `src/agents/graph.py`.

---

## Project structure

```
github-agent/
├── .env                      # credentials (not committed)
├── pyproject.toml
├── README.md
├── resources/                # GitHub App private key (.pem)
└── src/
    ├── __init__.py
    ├── workflow/
    │   └── main.py           # linear release-notes graph
    └── agents/
        ├── graph.py          # multi-agent coordinator + subagents
        └── utils.py          # tool renaming + per-subagent tool filters
```

---

## Notes & limitations

- **Groq free-tier token limit:** the free / on-demand tier caps usage at **8,000 tokens per minute (TPM)**. Each model call costs `prompt + max_tokens`. Large, multi-step tasks (e.g. "write docs and raise a PR") accumulate context and can exceed this limit, returning `413 Request too large`. The model is configured with `max_tokens=2048` and trimmed prompts to help stay under the cap; for heavier workloads, upgrade the Groq tier or use a higher-limit model.
- **`langchain-community` is deprecated:** the GitHub toolkit is imported from the now-sunset `langchain-community` package, so a `DeprecationWarning` is expected. It still works; the long-term path is implementing GitHub tools directly with `PyGithub` or via an MCP server.
- **No releases yet:** GitHub's "get latest release" returns `404` when a repo has no published releases. `main.py` handles this gracefully and treats it as a first release.

---

## License

MIT
