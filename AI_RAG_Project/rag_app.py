import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from flask import Flask, jsonify, render_template_string, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


TEXT_EXTENSIONS = {".css", ".html", ".ipynb", ".json", ".md", ".py", ".txt"}
EXCLUDED_DIRECTORIES = {
    ".git",
    ".idea",
    "__pycache__",
    "artifacts",
    "data",
    "output_plots",
    "results",
    "venv",
}


@dataclass(frozen=True)
class DocumentChunk:
    source: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    source: str
    text: str
    score: float


class RAGEngine:
    def __init__(self, root: Path, ollama_url: str, ollama_model: str) -> None:
        self.root = root.resolve()
        self.ollama_url = ollama_url.rstrip("/")
        self.ollama_model = ollama_model
        self.chunks = self._load_chunks()
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.document_matrix = self.vectorizer.fit_transform(
            [chunk.text for chunk in self.chunks]
        )

    def _load_chunks(self) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []

        for path in self.root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
                continue

            relative_path = path.relative_to(self.root)
            if any(
                part in EXCLUDED_DIRECTORIES
                for part in relative_path.parts
            ):
                continue

            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            normalized = re.sub(r"\s+", " ", text).strip()
            if not normalized:
                continue

            for start in range(0, len(normalized), 780):
                chunk_text = normalized[start:start + 900]
                if chunk_text:
                    chunks.append(
                        DocumentChunk(
                            source=relative_path.as_posix(),
                            text=chunk_text,
                        )
                    )

        if not chunks:
            raise RuntimeError(f"No text documents found under {self.root}")
        return chunks

    def retrieve(self, question: str, top_k: int = 4) -> list[SearchResult]:
        query_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self.document_matrix)[0]
        indices = scores.argsort()[::-1][:top_k]

        return [
            SearchResult(
                source=self.chunks[index].source,
                text=self.chunks[index].text,
                score=float(scores[index]),
            )
            for index in indices
            if scores[index] > 0
        ]

    def ask(self, question: str, top_k: int = 4) -> dict[str, object]:
        hits = self.retrieve(question, top_k=top_k)
        if not hits:
            return {
                "answer": "По текущему набору документов ответ не найден.",
                "sources": [],
                "mode": "extractive",
            }

        context = "\n\n".join(
            f"[Источник: {hit.source}]\n{hit.text}"
            for hit in hits
        )
        llm_answer = self._ask_ollama(question, context)
        sources = [hit.source for hit in hits]

        if llm_answer:
            return {
                "answer": llm_answer,
                "sources": sources,
                "mode": "ollama",
            }

        snippets = [
            f"{re.sub(r'\s+', ' ', hit.text).strip()[:450]}… "
            f"[{hit.source}]"
            for hit in hits
        ]
        return {
            "answer": "Найдено по документам:\n\n"
            + "\n\n".join(snippets),
            "sources": sources,
            "mode": "extractive",
        }

    def _ask_ollama(self, question: str, context: str) -> str | None:
        prompt = (
            "Ответь на вопрос только по контексту ниже. "
            "Если контекста недостаточно, прямо скажи об этом.\n\n"
            f"Контекст:\n{context}\n\nВопрос: {question}"
        )
        payload = json.dumps(
            {
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False,
            }
        ).encode("utf-8")
        request = Request(
            f"{self.ollama_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=12) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (URLError, TimeoutError, json.JSONDecodeError, OSError):
            return None

        answer = result.get("response")
        return answer.strip() if isinstance(answer, str) and answer.strip() else None


PAGE = """
<!doctype html>
<html lang="ru">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>AI Knowledge Assistant</title>
    <style>
        :root { color-scheme: dark; font-family: Arial, sans-serif; }
        body {
            margin: 0;
            min-height: 100vh;
            background: radial-gradient(circle at top, #173b67, #07111f 55%);
            color: #eef7ff;
        }
        main {
            width: min(900px, calc(100% - 32px));
            margin: 0 auto;
            padding: 64px 0;
        }
        .card {
            padding: 36px;
            border: 1px solid #36506d;
            border-radius: 24px;
            background: rgba(10, 24, 40, .92);
            box-shadow: 0 24px 80px #0008;
        }
        h1 { margin-top: 0; font-size: clamp(2rem, 6vw, 4rem); }
        form { display: grid; gap: 12px; margin-top: 28px; }
        input, button {
            font: inherit;
            padding: 14px 16px;
            border-radius: 12px;
        }
        input {
            border: 1px solid #4a6685;
            background: #091829;
            color: white;
        }
        button {
            border: 0;
            cursor: pointer;
            font-weight: bold;
            background: linear-gradient(135deg, #38bdf8, #818cf8);
            color: #07111f;
        }
        #answer { white-space: pre-wrap; line-height: 1.55; }
        #sources { color: #9fc3e6; }
    </style>
</head>
<body>
<main>
    <section class="card">
        <p>LOCAL RAG ASSISTANT</p>
        <h1>AI Knowledge Assistant</h1>
        <p>Вопросы по файлам портфолио: поиск контекста, источники и LLM-ответ.</p>
        <form id="question-form">
            <input id="question" name="question" required
                   placeholder="Какой проект использует Flask и Random Forest?">
            <button type="submit">Спросить</button>
        </form>
        <h2 id="mode"></h2>
        <p id="answer"></p>
        <ul id="sources"></ul>
    </section>
</main>
<script>
const form = document.querySelector("#question-form");
form.addEventListener("submit", async event => {
    event.preventDefault();
    const question = document.querySelector("#question").value;
    document.querySelector("#answer").textContent = "Ищу контекст...";
    const response = await fetch("/api/ask", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({question})
    });
    const result = await response.json();
    document.querySelector("#mode").textContent = "Режим: " + result.mode;
    document.querySelector("#answer").textContent = result.answer;
    document.querySelector("#sources").innerHTML =
        (result.sources || []).map(source => `<li>${source}</li>`).join("");
});
</script>
</body>
</html>
"""


def create_app(engine: RAGEngine) -> Flask:
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False

    @app.get("/")
    def index():
        return render_template_string(PAGE)

    @app.post("/api/ask")
    def api_ask():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "JSON object is required"}), 400

        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            return jsonify({"error": "question must be a non-empty string"}), 400

        return jsonify(engine.ask(question.strip()))

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone AI RAG assistant"
    )
    parser.add_argument("question", nargs="?", help="Question for the assistant")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--ollama-model", default="llama3.2:3b")
    parser.add_argument("--web", action="store_true", help="Run Flask web UI")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    engine = RAGEngine(
        root=args.root,
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
    )

    if args.web:
        create_app(engine).run(host="0.0.0.0", port=args.port, debug=False)
        return

    if not args.question:
        raise SystemExit("Provide a question or use --web")

    result = engine.ask(args.question)
    print(f"\nРежим: {result['mode']}")
    print(result["answer"])
    if result["sources"]:
        print("\nИсточники:")
        for source in result["sources"]:
            print(f"- {source}")


if __name__ == "__main__":
    main()
