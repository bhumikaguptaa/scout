from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from dotenv import load_dotenv  # allows us to work with .env

from langchain_openai import OpenAIEmbeddings          # RAG: embeddings model
from langchain_community.vectorstores import FAISS     # RAG: vector store

# load the key from the .env files and connet to the OpenAI API
load_dotenv()
MODEL_LLM = "openai:gpt-4o-mini"
MODEL = init_chat_model(MODEL_LLM, temperature=0.8)

# RAG: load the FAISS index from disk
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

# The system prompt will define the general behavior and purpose of our agent
SYSTEM_PROMPT = """
    You are an AI assistant. Answer questions using ONLY the context provided to you.
    If the answer is not found in the context, say "I don't have that information in my documents."
    Do not use any outside knowledge.
"""

agent = create_agent(
    model = MODEL,
    tools = [],
    system_prompt=SYSTEM_PROMPT
)

chat_history = []

# this look controls the conversation
while True:
    # allow the user to type in their prompt
    user_prompt = input("Ask a question about the Earth or the Moon or type 'quit' to exit")

    # break the loop (end the conversation) if they typed in 'quit'
    if user_prompt == 'quit':
        break

    # RAG: retrieve relevant chunks and prepend them to the user prompt
    docs = vectorstore.similarity_search(user_prompt, k=2)

    context = "\n\n".join([doc.page_content for doc in docs])
    augmented_prompt = f"Use this context to help answer:\n\n{context}\n\nQuestion: {user_prompt}"

    # this is for us to see what the new prompt looks like
    # \n is a special character that adds a new line in a string.
    # \n\n adds two empty lines. This is done so the LLM can make a clearer distinction
    # between the chunks instead of "thinking" of them as the same paragraph
    print(augmented_prompt)

    # append the user prompt to the messages so the LLM can respond
    chat_history.append({"role": "user", "content": augmented_prompt})

    # get the response from the LLM
    results = agent.invoke({"messages": chat_history})
    assistant_message = results["messages"][-1].content

    # print the response
    print(assistant_message)

    # append the response to the conversation history so it's part of the context for the
    # next part of the conversation
    chat_history.append({"role": "assistant", "content": assistant_message})
