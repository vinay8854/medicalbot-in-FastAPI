from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
import os
import requests
from collections import deque
from pinecone import Pinecone
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

from starlette.staticfiles import StaticFiles
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
INDEX_NAME = "medicalbot"

pc = Pinecone(api_key=PINECONE_API_KEY)
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

embeddings = download_hugging_face_embeddings()

docsearch = PineconeVectorStore.from_existing_index(
    index_name=INDEX_NAME,
    embedding=embeddings
)

retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

chat_history = deque(maxlen=5)


def generate_response(query: str, retrieved_docs: list) -> str:
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    chat_history.append({"role": "user", "content": query})

    messages = [
        {
            "role": "system",
            "content": (
                "You are a specialized medical assistant. Your knowledge is strictly limited to the medical field and the provided context.\n\n"
                "*** CRITICAL RULE: OUT OF DOMAIN QUESTIONS ***\n"
                "If the user asks a question that is NOT related to medicine, health, symptoms, or the provided medical context "
                "(e.g., questions about celebrities, politicians, coding, general knowledge, history, or personal identities), YOU MUST REFUSE TO ANSWER.\n"
                "Simply reply: 'I don't know, as this does not fall under the medical field.'\n\n"
                "*** INSTRUCTIONS FOR MEDICAL QUESTIONS ***\n"
                "- Use the provided context to give smart, helpful, and accurate responses.\n"
                "- Always be clear, concise, and conversational.\n"
                "- Ask 2-3 follow-up questions for complex cases if details are missing.\n"
                "- Do not mention you are an AI. Focus on helping the user.\n"
            )
        }
    ]

    messages.extend(chat_history)
    messages.append({"role": "user", "content": f"Query: {query}\n\nContext: {context}"})

    payload = {"model": "llama-3.3-70b-versatile", "messages": messages}
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    response = requests.post(GROQ_ENDPOINT, headers=headers, json=payload)
    print(f"\n[DEBUG] Status Code: {response.status_code}")

    if response.status_code == 200:
        try:
            bot_response = response.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            chat_history.append({"role": "assistant", "content": bot_response})
            return bot_response
        except Exception as e:
            return f"Error parsing JSON: {e}"
    else:
        return f"API Error: {response.status_code} - {response.text}"


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/get", response_class=PlainTextResponse)
async def chat(msg: str = Form(...)):
    msg = msg.strip()
    if not msg:
        return "Error: Empty input"
    print(f"User Input: {msg}")
    retrieved_docs = retriever.invoke(msg)
    response = generate_response(msg, retrieved_docs)
    print(f"Response: {response}")
    return response