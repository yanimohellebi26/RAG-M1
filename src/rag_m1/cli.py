"""CLI — Interface en ligne de commande pour RAG-M1."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from rag_m1.logging import setup_logging

app = typer.Typer(
    name="rag-m1",
    help="🎓 Système RAG Multi-Agents pour Cours M1 Informatique",
    add_completion=False,
)
console = Console()


@app.command()
def index(
    force: bool = typer.Option(False, "--force", "-f", help="Réindexation complète"),
    courses_dir: str | None = typer.Option(None, "--dir", "-d", help="Répertoire des cours"),
) -> None:
    """📚 Indexe les documents de cours dans le vector store."""
    setup_logging()
    from rag_m1.ingestion.pipeline import run_indexation

    console.print(Panel("📚 Indexation des cours M1", style="bold blue"))

    path = Path(courses_dir) if courses_dir else None
    stats = run_indexation(courses_dir=path, force=force)

    table = Table(title="Résultats de l'indexation")
    table.add_column("Métrique", style="cyan")
    table.add_column("Valeur", style="green")
    table.add_row("Documents chargés", str(stats["documents"]))
    table.add_row("Chunks créés", str(stats["chunks"]))
    table.add_row("Points indexés", str(stats["points"]))
    console.print(table)


@app.command()
def ask(
    query: str = typer.Argument(..., help="Question à poser"),
    agent: str | None = typer.Option(None, "--agent", "-a", help="Agent spécifique"),
    course: str | None = typer.Option(None, "--course", "-c", help="Code matière"),
) -> None:
    """❓ Pose une question au système RAG."""
    setup_logging()

    async def _ask() -> None:
        from rag_m1.agents.llm_client import LLMError
        from rag_m1.agents.orchestrator import InvalidRequestError, Orchestrator

        orchestrator = Orchestrator()
        context = {}
        if course:
            context["course_filter"] = course

        try:
            response = await orchestrator.process(query, context, agent=agent)
        except (InvalidRequestError, LLMError) as e:
            console.print(f"[red]{escape(str(e))}[/]")
            raise typer.Exit(1) from e
        finally:
            await orchestrator.llm.close()

        # Affichage
        console.print()
        console.print(Panel(f"Agent: {response.agent_name}", style="bold magenta"))
        console.print(Markdown(response.content))

        if response.sources:
            console.print()
            src_table = Table(title="📎 Sources")
            src_table.add_column("Matière", style="cyan")
            src_table.add_column("Document", style="white")
            src_table.add_column("Type", style="yellow")
            src_table.add_column("Score", style="green")
            for s in response.sources[:5]:
                src_table.add_row(
                    s.get("course", ""),
                    s.get("title", ""),
                    s.get("type", ""),
                    f"{s.get('score', 0):.3f}",
                )
            console.print(src_table)

    asyncio.run(_ask())


@app.command()
def chat() -> None:
    """💬 Lance le mode conversation interactif."""
    setup_logging()

    async def _chat() -> None:
        from rag_m1.agents.orchestrator import Orchestrator

        orchestrator = Orchestrator()

        console.print(
            Panel(
                "🎓 RAG-M1 — Assistant Multi-Agents pour Cours M1\n"
                "Tapez 'quit' pour quitter, 'clear' pour effacer l'historique,\n"
                "'agents' pour lister les agents, 'status' pour voir le status.",
                style="bold blue",
            )
        )

        while True:
            try:
                query = console.input("\n[bold green]Vous >[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                console.print("[yellow]Au revoir ! 👋[/]")
                break
            if query.lower() == "clear":
                orchestrator.clear_history()
                for agent in orchestrator.agents.values():
                    agent.clear_history()
                console.print("[yellow]Historique effacé.[/]")
                continue
            if query.lower() == "agents":
                for info in orchestrator.list_agents():
                    console.print(f"  [cyan]{info['name']}[/] — {info['description']}")
                continue
            if query.lower() == "status":
                from rag_m1.ingestion.vectorstore import get_collection_info

                info = get_collection_info()
                console.print(f"  Collection: {info.get('name', 'N/A')}")
                console.print(f"  Points: {info.get('points_count', 'N/A')}")
                console.print(f"  Status: {info.get('status', 'N/A')}")
                continue

            # Traitement de la requête
            with console.status("[bold blue]Réflexion en cours...[/]"):
                try:
                    response = await orchestrator.process(query)
                except Exception as e:
                    console.print(f"[red]Erreur: {e}[/]")
                    continue

            console.print(f"\n[bold magenta]({response.agent_name})[/]")
            console.print(Markdown(response.content))

            if response.sources:
                console.print()
                for s in response.sources[:3]:
                    console.print(
                        f"  📎 [{s.get('course', '')}] {s.get('title', '')} "
                        f"({s.get('type', '')}) — {s.get('score', 0):.3f}"
                    )

    asyncio.run(_chat())


@app.command()
def serve() -> None:
    """🚀 Démarre le serveur API FastAPI."""
    from rag_m1.api.server import start_server

    console.print(Panel("🚀 Démarrage du serveur API RAG-M1", style="bold green"))
    start_server()


@app.command()
def courses() -> None:
    """📋 Liste les matières M1 configurées."""
    from rag_m1.courses import get_all_courses

    table = Table(title="🎓 Matières M1 Informatique")
    table.add_column("Code", style="cyan", no_wrap=True)
    table.add_column("Matière", style="white")
    table.add_column("Répertoire", style="yellow")
    table.add_column("Mots-clés", style="dim")

    for c in get_all_courses():
        table.add_row(
            c.code,
            c.name_fr,
            c.directory,
            ", ".join(c.keywords[:5]),
        )

    console.print(table)


@app.command()
def status() -> None:
    """📊 Affiche le status du système."""
    from rag_m1.ingestion.vectorstore import get_collection_info
    from rag_m1.mcp.manager import MCPManager

    # Collection info
    collection = get_collection_info()
    console.print(Panel("📊 Status du Système RAG-M1", style="bold blue"))

    table = Table(title="Vector Store (Qdrant)")
    table.add_column("Propriété", style="cyan")
    table.add_column("Valeur", style="green")
    for k, v in collection.items():
        table.add_row(k, str(v))
    console.print(table)

    # MCP Servers
    mcp = MCPManager()
    mcp_table = Table(title="Serveurs MCP")
    mcp_table.add_column("Nom", style="cyan")
    mcp_table.add_column("Description", style="white")
    mcp_table.add_column("Commande", style="yellow")
    for s in mcp.list_servers():
        mcp_table.add_row(s["name"], s["description"], s["command"])
    console.print(mcp_table)


if __name__ == "__main__":
    app()
