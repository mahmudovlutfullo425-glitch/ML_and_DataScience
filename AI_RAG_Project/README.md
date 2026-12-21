# AI Knowledge Assistant

Самостоятельный RAG-проект для поиска ответов по локальному портфолио
проектов. Программный код полностью находится в одном файле `rag_app.py`.

## Что демонстрирует проект

- локальный retrieval на TF-IDF и cosine similarity;
- поиск релевантных фрагментов по текстовым файлам;
- генерация ответа через локальный Ollama;
- extractive fallback, если Ollama не установлен;
- список источников для каждого ответа;
- REST API и веб-интерфейс;
- CLI-запуск без внешних API-ключей.

## Установка

```powershell
cd "C:\Users\Asus ROG Zephyrus\Downloads\Projects\AI_RAG_Project"
python -m pip install -r requirements.txt
```

## CLI

```powershell
python rag_app.py "Какой проект использует Flask и Random Forest?"
```

## Веб-интерфейс

```powershell
python rag_app.py --web
```

Откройте `http://localhost:8000`.

## REST API

```http
POST /api/ask
Content-Type: application/json
```

```json
{"question": "Какой проект использует Flask и Random Forest?"}
```

## LLM через Ollama

Если Ollama установлен, приложение автоматически использует модель
`llama3.2:3b`. Без Ollama сохраняется рабочий extractive RAG.

```powershell
ollama pull llama3.2:3b
ollama serve
```
