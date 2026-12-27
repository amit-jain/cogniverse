"""Command routing for messaging gateway.

Maps slash commands, plain text and uploads to the request the runtime gets:
the gateway's, with what the message fixes of its route, or one agent's when
the command asks for that agent.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional

logger = logging.getLogger(__name__)

GATEWAY_AGENT = "gateway_agent"

# Commands that ask for one agent on purpose.
AGENT_COMMANDS = {
    "/research": "deep_research_agent",
    "/code": "coding_agent",
}

# Commands the gateway answers in the form of reply they fix. The gateway
# decides the source, and the agent is the one the tenant's routes name.
FORM_COMMANDS = {
    "/search": "raw_results",
    "/summarize": "summary",
    "/report": "detailed_report",
}

# The source an upload is searched in; the reply is its hits.
UPLOAD_SOURCES = {"photo": "image", "video": "video"}

# A request that lists hits and writes no answer from them.
HITS_ONLY = "never"

FAMILY_COMMANDS = {
    "/wiki": "is_wiki",
    "/instructions": "is_instructions",
    "/memories": "is_memories",
    "/jobs": "is_jobs",
}

HELP_TEXT = """Available commands:

/search <query> — Search videos, images, documents
/summarize <query> — Get a summary of search results
/report <query> — Generate a detailed analysis report
/research <query> — Deep research across multiple sources
/code <query> — Code search and analysis
/wiki save — Save the current session to the wiki
/wiki search <query> — Search the wiki knowledge base
/wiki topic <name> — Look up a topic page by name
/wiki index — Show the wiki index
/wiki lint — Check wiki for orphan, stale, or empty pages
/instructions set <text> — Set custom agent instructions for your tenant
/instructions show — Show current tenant instructions
/memories list — List memories (add agent=<name> to filter)
/memories clear strategies — Clear strategy learner memories
/jobs list — List scheduled agent jobs
/jobs create "<cron>" <query> — Create a new scheduled job
/jobs delete <job_id> — Delete a scheduled job
/help — Show this message

Or just send a message — it will be automatically routed to the best agent.

Send images or videos to search for similar content."""


@dataclass
class ParsedCommand:
    """Result of parsing a user message."""

    agent_name: str
    query: str
    is_command: bool
    # What the message fixes of the gateway's route (``source``, ``form``),
    # and whether its reply is the hits alone.
    route: Optional[Dict[str, str]] = None
    answer: Optional[str] = None
    is_registration: bool = False
    registration_token: Optional[str] = None
    is_help: bool = False
    has_media: bool = False
    media_type: Optional[str] = None
    media_file_id: Optional[str] = None
    is_wiki: bool = False
    wiki_subcommand: Optional[str] = None
    is_instructions: bool = False
    instructions_subcommand: Optional[str] = None
    is_memories: bool = False
    memories_subcommand: Optional[str] = None
    is_jobs: bool = False
    jobs_subcommand: Optional[str] = None


def parse_message(
    text: Optional[str] = None,
    has_photo: bool = False,
    has_video: bool = False,
    photo_file_id: Optional[str] = None,
    video_file_id: Optional[str] = None,
) -> ParsedCommand:
    """Parse a message into a routable command.

    Args:
        text: Message text (may be None for media-only messages)
        has_photo: Whether message contains a photo
        has_video: Whether message contains a video
        photo_file_id: Telegram file ID for photo
        video_file_id: Telegram file ID for video
    """
    if has_photo or has_video:
        media_type = "photo" if has_photo else "video"
        file_id = photo_file_id if has_photo else video_file_id
        # A photo is searched by its content: the gateway carries its bytes to
        # the tenant's image search. A video file has no single query
        # embedding, so its caption is searched for in the tenant's videos.
        if has_photo:
            query = text or "Find visually similar images"
        else:
            query = text or "Find similar video content"
        return ParsedCommand(
            agent_name=GATEWAY_AGENT,
            query=query,
            is_command=False,
            route={"source": UPLOAD_SOURCES[media_type], "form": "raw_results"},
            answer=HITS_ONLY,
            has_media=True,
            media_type=media_type,
            media_file_id=file_id,
        )

    if not text:
        return ParsedCommand(
            agent_name=GATEWAY_AGENT,
            query="",
            is_command=False,
        )

    text = text.strip()

    # Match the command TOKEN exactly, with any "@botname" suffix stripped —
    # Telegram appends it in group chats. A startswith match bled the suffix
    # into the query ("/search@bot cats" → "@bot cats") and misrouted every
    # prefix collision ("/codebase scan" → coding_agent with "base scan").
    head, _, rest = text.partition(" ")
    command = head.split("@", 1)[0].lower() if head.startswith("/") else ""
    rest = rest.strip()

    if command == "/start":
        return ParsedCommand(
            agent_name="",
            query="",
            is_command=True,
            is_registration=True,
            registration_token=rest or None,
        )

    if command == "/help":
        return ParsedCommand(
            agent_name="",
            query="",
            is_command=True,
            is_help=True,
        )

    if command in FAMILY_COMMANDS:
        parts = rest.split(maxsplit=1)
        subcmd = parts[0] if parts else ""
        arg = parts[1] if len(parts) > 1 else ""
        return ParsedCommand(
            agent_name="",
            query=arg,
            is_command=True,
            **{
                FAMILY_COMMANDS[command]: True,
                f"{command[1:]}_subcommand": subcmd,
            },
        )

    form = FORM_COMMANDS.get(command)
    agent = GATEWAY_AGENT if form else AGENT_COMMANDS.get(command)
    if agent:
        if not rest:
            return ParsedCommand(
                agent_name=agent,
                query="",
                is_command=True,
                is_help=True,
            )
        return ParsedCommand(
            agent_name=agent,
            query=rest,
            is_command=True,
            route={"form": form} if form else None,
            answer=HITS_ONLY if form == "raw_results" else None,
        )

    return ParsedCommand(
        agent_name=GATEWAY_AGENT,
        query=text,
        is_command=False,
    )
