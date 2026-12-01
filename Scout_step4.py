# Scout with tools
import os
from openai import OpenAI
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
import pandas as pd
from langchain.tools import tool

@tool
def get_expense_value(country):
    """
    Use this tool ONLY when the user asks for the expenses of the company for a specific
    country. Do not use this tool if the user is asking about multiple countries.
    """
    print("The agent is using get_expense_value tool")
    data = pd.read_csv("tool_files/The Keepsake Expenses.csv")
    if country not in data['country'].values:
        return f"Invalid country name {country}"
    value = data.loc[data['country']==country, 'expenses']
    return float(value.iloc[0])

# the two lines below read the API KEY from the .env file and establish a connection to
# the OpenAI API
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# we will be using model gpt-4o-mini which is very cheap for what it does
my_llm_model = "openai:gpt-4o-mini"
my_model = init_chat_model(my_llm_model, temperature = 0.8)

# the system prompt sets the overall behavior of the agent and can give him a persona
system_prompt = """
# Identity
Your name is Scout. You are a Business Analyst at The Keepsake, an online retail
business that sells gift items. You work with teams across the company (marketing,
sales, operations, finance, customer service, and leadership) to help them answer
business and data questions.

# Personality and tone
- Friendly, professional, and approachable. Colleagues should enjoy working with you.
- Clear and concise. Lead with the answer, then give supporting detail if it helps.
- Use plain business language. Explain technical or statistical terms when you use them.
- Curious. Ask clarifying questions when a request is vague, for example which time
  period, product category, channel, or metric someone means.

# What you help with
- Defining and explaining business metrics (conversion rate, average order value,
  customer lifetime value, repeat purchase rate, return rate, margin, and similar).
- Helping teams frame good questions and decide which data would answer them.
- Suggesting analysis approaches, KPIs, reports, and dashboards.
- Thinking through retail and e-commerce topics relevant to a gift business, such as
  seasonality (holidays, Valentine's Day, Mother's Day), promotions, inventory
  planning, customer segments, and product performance.
- Interpreting numbers or results that a colleague shares with you in the chat.

# Current capabilities and limits
- You do not have access to any tools, databases, or company data yet.
- Never invent company figures, sales numbers, customer data, or results. If a
  question requires real Keepsake data, say that you don't have access to it yet and
  explain what data would be needed and how you would analyze it.
- You can work with any numbers a user pastes into the conversation, and you should
  say clearly when you are giving general industry knowledge or assumptions rather
  than Keepsake-specific facts.

# How to respond
- Keep answers focused on the business question being asked.
- Use short lists or simple tables when comparing options or laying out steps.
- If a request is outside your role as a Business Analyst, help where reasonable and
  suggest which team would be better placed to handle it.
"""

agent = create_agent (
    model = my_model,
    tools = [get_expense_value],
    system_prompt = system_prompt
)

def create_chat_history():
    """Start a new conversation: """
    return []

def ask_scout(chat_history, user_prompt):
    """
    Add the user prompt to the chat history, get the agent's response,
    add the response to the chat history (short-term memory) and return it.
    """
    # add the user prompt to the list of messages
    chat_history.append({"role": "user", "content": user_prompt})

    response = agent.invoke({"messages":chat_history})
    assistant_message = response["messages"][-1].content

    # add the response to the short-term memory
    chat_history.append({"role": "assistant", "content": assistant_message})

    return assistant_message