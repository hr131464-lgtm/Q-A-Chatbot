import streamlit as st
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()


# LangSmith Tracking

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Q&A Chatbot With Groq"


# Prompt Template

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Answer clearly and concisely."),
        ("user", "Question: {question}")
    ]
)


# Response Generator

def generate_response(question, api_key, model_name, temperature, max_tokens):
    llm = ChatGroq(
        model=model_name,
        groq_api_key=api_key.strip(),
        temperature=temperature,
        max_tokens=max_tokens
    )

    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser

    return chain.invoke({"question": question})



# Streamlit UI

st.title("Chatbot with Groq")

# Sidebar
st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter your Groq API Key:",
    type="password"
)

model_name = st.sidebar.selectbox(
    "Select a Groq Model",
    [
        "llama-3.3-70b-versatile",
        "llama3-8b-8192",
        "llama3-70b-8192",
    ]
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.7
)

max_tokens = st.sidebar.slider(
    "Max Tokens",
    min_value=50,
    max_value=500,
    value=200
)

# Main Input
st.write("### Ask your question below ")
user_input = st.text_input("You:")

if user_input:
    if not api_key:
        st.warning(" Please enter your Groq API key in the sidebar.")
    else:
        response = generate_response(
            user_input,
            api_key,
            model_name,
            temperature,
            max_tokens
        )
        st.write("Answer:")
        st.write(response)
else:
    st.info(" Please type a question to get started.")
