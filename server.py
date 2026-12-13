
import json
import logging
import re
import tempfile
import threading

from pathlib import Path
from typing import Annotated

import arxiv

from pydantic import BaseModel, Field
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PAPER_DIR = BASE_DIR / "papers"

PAPER_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("research-mcp")

storage_lock = threading.RLock()


# --------------------------------------------------
# MCP Server
# --------------------------------------------------

mcp = MCPServer(
    "research",
    instructions=(
        "Research server for searching arXiv papers, "
        "retrieving saved paper metadata and preparing "
        "research summaries."
    ),
)


# --------------------------------------------------
# Structured Output Models
# --------------------------------------------------

class Paper(BaseModel):
    paper_id: str
    title: str
    authors: list[str]
    summary: str
    pdf_url: str
    published: str


class SearchPapersOutput(BaseModel):
    topic: str
    total_results: int
    papers: list[Paper]


class PaperDetails(BaseModel):
    found: bool
    paper: Paper | None = None
    message: str


# --------------------------------------------------
# Storage Helpers
# --------------------------------------------------

def create_topic_slug(topic: str) -> str:
    """Create a safe filesystem directory name."""

    slug = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        topic.strip().lower(),
    ).strip("_")

    if not slug:
        raise ToolError("Invalid topic name.")

    return slug[:80]


def get_topic_file(topic: str) -> Path:
    slug = create_topic_slug(topic)

    path = (PAPER_DIR / slug / "papers_info.json").resolve()

    if not path.is_relative_to(PAPER_DIR.resolve()):
        raise ToolError("Invalid storage path.")

    return path


def load_papers(file_path: Path) -> dict:
    if not file_path.exists():
        return {}

    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Invalid paper storage format.")

        return data

    except (json.JSONDecodeError, OSError, ValueError) as exc:
        logger.exception("Failed to read paper storage")
        raise ToolError("Could not read saved paper information.") from exc


def save_papers(file_path: Path, papers: dict) -> None:
    """Write JSON atomically to avoid partial-file corruption."""

    file_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=file_path.parent,
            delete=False,
            suffix=".tmp",
        ) as temp_file:

            json.dump(papers, temp_file, indent=2)
            temp_path = Path(temp_file.name)

        temp_path.replace(file_path)

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def find_saved_paper(paper_id: str) -> Paper | None:
    """Search saved topic directories for a paper ID."""

    with storage_lock:
        for file_path in PAPER_DIR.glob("*/papers_info.json"):

            try:
                papers = load_papers(file_path)

                if paper_id in papers:
                    return Paper.model_validate(papers[paper_id])

            except ToolError:
                logger.warning(
                    "Skipping unreadable storage file: %s",
                    file_path,
                )
                continue

    return None


# --------------------------------------------------
# Tool 1: Search Papers
# --------------------------------------------------

@mcp.tool(title="Search arXiv Papers")
def search_papers(
    topic: Annotated[
        str,
        Field(min_length=2, max_length=200)
    ],
    max_results: Annotated[
        int,
        Field(ge=1, le=20)
    ] = 5,
) -> SearchPapersOutput:
    """
    Search arXiv for research papers on a topic.

    Searches for relevant papers, stores their metadata
    locally and returns structured paper information.
    """

    topic = topic.strip()

    if not topic:
        raise ToolError("Topic cannot be empty.")

    try:
        arxiv_client = arxiv.Client()

        search = arxiv.Search(
            query=topic,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        papers = []

        for result in arxiv_client.results(search):

            paper = Paper(
                paper_id=result.get_short_id(),
                title=result.title,
                authors=[
                    author.name for author in result.authors
                ],
                summary=result.summary,
                pdf_url=result.pdf_url,
                published=str(result.published.date()),
            )

            papers.append(paper)

    except Exception as exc:
        logger.exception("arXiv search failed")
        raise ToolError("Unable to search arXiv right now.") from exc

    # Persist the results.
    file_path = get_topic_file(topic)

    with storage_lock:
        saved_papers = load_papers(file_path)

        for paper in papers:
            saved_papers[paper.paper_id] = paper.model_dump()

        save_papers(file_path, saved_papers)

    logger.info(
        "Found %s papers for topic: %s",
        len(papers),
        topic,
    )

    return SearchPapersOutput(
        topic=topic,
        total_results=len(papers),
        papers=papers,
    )


# --------------------------------------------------
# Tool 2: Extract Paper Information
# --------------------------------------------------

@mcp.tool(title="Get Paper Information")
def extract_info(paper_id: str) -> PaperDetails:
    """
    Retrieve previously saved information about an arXiv paper.

    Provide the paper ID, for example 2401.12345.
    """

    paper_id = paper_id.strip()

    if not paper_id:
        raise ToolError("Paper ID cannot be empty.")

    paper = find_saved_paper(paper_id)

    if paper is None:
        return PaperDetails(
            found=False,
            message=f"No saved information found for {paper_id}.",
        )

    return PaperDetails(
        found=True,
        paper=paper,
        message="Paper information retrieved successfully.",
    )


# --------------------------------------------------
# Resource: Read a Saved Paper
# --------------------------------------------------

@mcp.resource("papers://{paper_id}")
def paper_resource(paper_id: str) -> str:
    """
    Read the saved metadata of a paper using its paper ID.

    Example URI: papers://2401.12345
    """

    paper = find_saved_paper(paper_id)

    if paper is None:
        raise ToolError(
            f"Paper {paper_id} was not found in saved research."
        )

    return paper.model_dump_json(indent=2)


# --------------------------------------------------
# Prompt: Research Paper Analysis
# --------------------------------------------------

@mcp.prompt(title="Analyze Research Paper")
def analyze_paper(paper_id: str) -> str:
    """
    Generate a reusable research-paper analysis prompt.
    """

    return f"""
    Analyze the academic paper with ID: {paper_id}

    If paper information is not already available,
    retrieve it using the research server.

    Provide the following analysis:

    1. Research problem
    2. Motivation and objectives
    3. Proposed methodology
    4. Architecture and techniques
    5. Important findings
    6. Limitations
    7. Future research opportunities

    Do not invent experimental results or citations.
    Clearly distinguish the paper's claims from your own analysis.
    """


# --------------------------------------------------
# Server Entry Point
# --------------------------------------------------

if __name__ == "__main__":
    logger.info("Starting Research MCP Server")
    mcp.run(transport="stdio")
