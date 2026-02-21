from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationChain
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder, HumanMessagePromptTemplate, SystemMessagePromptTemplate
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import os

app = FastAPI(title="AI Chatbot Builder", version="1.0.0")

# --- Chatbot Core ---
class ChatbotSession:
    def __init__(self, session_id: str, persona: str = "helpful assistant"):
        self.session_id = session_id
        self.llm = ChatOpenAI(
            model_name="gpt-4",
            temperature=0.7,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        self.memory = ConversationBufferWindowMemory(
            k=10,
            return_messages=True,
            memory_key="history"
        )
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(
                f"You are a {persona}. Be concise, friendly, and helpful."
            ),
            MessagesPlaceholder(variable_name="history"),
            HumanMessagePromptTemplate.from_template("{input}")
        ])
        self.chain = ConversationChain(
            llm=self.llm,
            memory=self.memory,
            prompt=self.prompt,
            verbose=False
        )

    def chat(self, message: str) -> str:
        return self.chain.predict(input=message)

    def reset(self):
        self.memory.clear()

    def get_history(self):
        return self.memory.load_memory_variables({}).get("history", [])


# In-memory session store (replace with Redis in production)
sessions: dict[str, ChatbotSession] = {}

def get_or_create_session(session_id: str, persona: str = "helpful assistant") -> ChatbotSession:
    if session_id not in sessions:
        sessions[session_id] = ChatbotSession(session_id, persona)
    return sessions[session_id]


# --- API Models ---
class ChatRequest(BaseModel):
    session_id: str
    message: str
    persona: Optional[str] = "helpful assistant"

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    message_count: int


# --- Routes ---
@app.get("/")
async def health():
    return {"status": "ok", "active_sessions": len(sessions)}

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        session = get_or_create_session(req.session_id, req.persona)
        reply = session.chat(req.message)
        history = session.get_history()
        return ChatResponse(
            session_id=req.session_id,
            reply=reply,
            message_count=len(history)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/chat/{session_id}")
async def reset_session(session_id: str):
    if session_id in sessions:
        sessions[session_id].reset()
        return {"message": f"Session {session_id} reset"}
    raise HTTPException(status_code=404, detail="Session not found")

@app.get("/chat/{session_id}/history")
async def get_history(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    history = sessions[session_id].get_history()
    return {"session_id": session_id, "history": [str(m) for m in history]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("chatbot:app", host="0.0.0.0", port=8001, reload=True)
