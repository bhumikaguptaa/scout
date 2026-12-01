#pip install openai python-dotenv
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key= os.getenv("OPENAI_API_KEY"))

my_model = "gpt-4o-mini"

system_prompt = """
Your name is Scout. You work for a company called Keepsake. 
Its an online retail business that sells gift items. 
You are a Business Analyst and you work with various teams in the comany 
to help them with data questions. You don't have access to tools or data yet
"""

chat_history = [{"role":"system" , "content": system_prompt}]

while True:
    user_prompt = input("Ask Scout a question")

    if user_prompt == 'quit':
        break

    chat_history.append({"role":"user" , "content":user_prompt})

    response = client.chat.completions.create(
        model= my_model,
        messages= chat_history
    )

    print(response.choices[0].message.content)

    chat_history.append({"role":"assistant" , "content":response.choices[0].message.content})