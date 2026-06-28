from enum import Enum
from typing import Annotated

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool, InjectedToolCallId
from langchain_community.agent_toolkits.github.toolkit import GitHubToolkit
from langchain_community.utilities.github import GitHubAPIWrapper
from langchain_core.messages import ToolMessage
from langchain_groq import ChatGroq
from langgraph.types import Command

from .utils import (
    rename_tool,
    get_issue_tools,
    get_release_tools,
    get_code_review_tools,
    get_documentation_tools,
)

load_dotenv()


llm = ChatGroq(model="openai/gpt-oss-120b", max_tokens=2048)
github = GitHubAPIWrapper()
toolkit = GitHubToolkit.from_github_api_wrapper(github, include_release_tools=True)
tools = [rename_tool(t) for t in toolkit.get_tools()]

# Creating Subagents
_documentation_agent = create_agent(
    model=llm,
    tools=get_documentation_tools(tools),
    name="documentation_agent",
    system_prompt=(
        "You are a documentation agent: write/update README and docs. "
        "Use create_file for new files, update_file with the SMALLEST OLD/NEW block for edits "
        "(never pass a whole file in one call). Keep tool arguments small. "
        "Report your result in the final message."
    ),
)

_release_notes_agent = create_agent(
    model=llm,
    tools=get_release_tools(tools),
    name="release_notes_agent",
    system_prompt=(
        "You are a release notes agent: generate clear release notes using the tools to gather the latest "
        "release, PRs, and changes. Highlight key features and fixes. "
        "Report the full notes in the final message."
    ),
)

_issue_agent = create_agent(
    model=llm,
    tools=get_issue_tools(tools),
    name="issue_agent",
    system_prompt=(
        "You are an issue management agent: search issues, fetch details, and comment using the tools. "
        "Report a summary of actions taken in the final message."
    ),
)

_code_review_agent = create_agent(
    model=llm,
    tools=get_code_review_tools(tools),
    name="code_review_agent",
    system_prompt=(
        "You are a code review agent: list open PRs, inspect changed files, and read sources using the tools. "
        "Give constructive feedback on quality and improvements. Report your full review in the final message."
    ),
)

# Enum for type-safe dispatch
class AgentName(str, Enum):
    DOCUMENTATION = "documentation_agent"
    RELEASE_NOTES = "release_notes_agent"
    ISSUE = "issue_agent"
    CODE_REVIEW = "code_review_agent"


# Subagent-as-tool wrappers
@tool(
    "documentation_agent",
    description=(
        "Handles project documentation tasks: writing/updating README files, API docs, and any "
        "other project documentation. Pass a clear description of the documentation task to perform."
    ),
)
def call_documentation_agent(
    task: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    result = _documentation_agent.invoke({"messages": [{"role": "user", "content": task}]})
    return Command(update={
        "messages": [ToolMessage(content=result["messages"][-1].content, tool_call_id=tool_call_id)]
    })


@tool(
    "release_notes_agent",
    description=(
        "Generates comprehensive release notes for new software versions by inspecting the latest "
        "releases, pull requests, and issues. Pass the release scope or version as the task."
    ),
)
def call_release_notes_agent(
    task: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    result = _release_notes_agent.invoke({"messages": [{"role": "user", "content": task}]})
    return Command(update={
        "messages": [ToolMessage(content=result["messages"][-1].content, tool_call_id=tool_call_id)]
    })


@tool(
    "issue_agent",
    description=(
        "Manages and resolves project issues: searching issues, retrieving issue details, and adding "
        "comments. Pass a clear description of the issue management task to perform."
    ),
)
def call_issue_agent(
    task: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    result = _issue_agent.invoke({"messages": [{"role": "user", "content": task}]})
    return Command(update={
        "messages": [ToolMessage(content=result["messages"][-1].content, tool_call_id=tool_call_id)]
    })


@tool(
    "code_review_agent",
    description=(
        "Reviews code changes and pull requests: lists open PRs, examines changed files, reads "
        "source files, and provides constructive feedback. Pass a description of the review task."
    ),
)
def call_code_review_agent(
    task: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    result = _code_review_agent.invoke({"messages": [{"role": "user", "content": task}]})
    return Command(update={
        "messages": [ToolMessage(content=result["messages"][-1].content, tool_call_id=tool_call_id)]
    })


# Main coordinator agent
github_agent = create_agent(
    model=llm,
    tools=[
        call_documentation_agent,
        call_release_notes_agent,
        call_issue_agent,
        call_code_review_agent,
    ],
    system_prompt=(
        "You are a GitHub coordinator. Delegate each task to ONE subagent tool: "
        "documentation_agent (docs/README), release_notes_agent (release notes), "
        "issue_agent (issues), code_review_agent (PR reviews). "
        "Do no GitHub work yourself; always delegate."
    ),
)


if __name__ == "__main__":
    # Minimal, low-token task to stay under the free-tier 8k TPM limit.
    res = github_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": "share me the documentation for the repository",
            }
        ]
    })
    print(res["messages"][-1].content)
