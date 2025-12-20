from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import pipeline
from typing import List
from pyngrok import ngrok

# Expose the port
public_url = ngrok.connect(8000)
print("Public URL:", public_url)

app = FastAPI()

# Load model once
try:
    pipe = pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
except:
    pipe = pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        device_map="auto"
    )

# Store conversation history
conversation_history = []

class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    message: str
    max_tokens: int = 100

class ChatResponse(BaseModel):
    response: str
    conversation: List[Message]

@app.post("/chat", response_model=ChatResponse)
def chat(data: ChatRequest):
    """Continuous chatting endpoint that maintains conversation history"""
    # Add user message to history
    conversation_history.append({"role": "user", "content": data.message})

    # Format the entire conversation for the model
    formatted = pipe.tokenizer.apply_chat_template(
        conversation_history,
        tokenize=False,
        add_generation_prompt=True
    )

    # Generate response
    output = pipe(
        formatted,
        max_new_tokens=data.max_tokens,
        do_sample=True,
        temperature=0.7
    )

    text = output[0]["generated_text"]
    response = text.split(formatted)[-1].strip()

    # Add assistant response to history
    conversation_history.append({"role": "assistant", "content": response})

    return ChatResponse(response=response, conversation=conversation_history)

@app.post("/reset")
def reset_conversation():
    """Reset the conversation history"""
    global conversation_history
    conversation_history = []
    return {"status": "Conversation history cleared"}

@app.get("/history")
def get_history():
    """Get the current conversation history"""
    return {"conversation": conversation_history}

@app.post("/generate")
def generate(data: ChatRequest):
    """Legacy endpoint - single message generation without history"""
    msgs = [{"role": "user", "content": data.message}]

    formatted = pipe.tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True
    )

    output = pipe(
        formatted,
        max_new_tokens=data.max_tokens,
        do_sample=True,
        temperature=0.7
    )

    text = output[0]["generated_text"]
    response = text.split(formatted)[-1].strip()

    return {"response": response}