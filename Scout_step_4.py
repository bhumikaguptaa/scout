# Scout with tools
import os
from openai import OpenAI
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from Scout_tools import query_transactions, get_expense_value, calculate_profit

# the two lines below read the API KEY from the .env file and establish a connection to
# the OpenAI API
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# we will be using model gpt-4o-mini which is very cheap for what it does
my_llm_model = "openai:gpt-4o-mini"
my_model = init_chat_model(my_llm_model, temperature = 0.8)

# the system prompt sets the overall behavior of the agent and can give him a persona
SYSTEM_PROMPT = """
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

# Your tools
You have three tools:
1. query_transactions - runs a SQL SELECT query on the company transaction database.
   Use it for revenue, sales, orders, products and customers.
2. get_expense_value - returns the expenses of the company for one country.
3. calculate_profit - subtracts expenses from revenue and returns the profit.

# How to calculate profit
Profit = revenue - expenses. When someone asks for the profit of a country:
1. First use query_transactions to get the total revenue for that country
   (SUM of LineRevenue where Country is that country).
2. Then use get_expense_value to get the expenses for that country.
3. Finally use calculate_profit with the revenue and the expenses.
Always use the calculate_profit tool instead of doing the subtraction yourself.
In your answer show the revenue, the expenses and the final profit.

# Rules
- Never invent company figures, sales numbers, customer data, or results.
  Always get real numbers from your tools.
- If a tool returns an error, explain the problem clearly.

# How to respond
- Keep answers focused on the business question being asked.
- Use short lists or simple tables when comparing options or laying out steps.
- If a request is outside your role as a Business Analyst, help where reasonable and
  suggest which team would be better placed to handle it.
"""

agent = create_agent (
    model = my_model,
    tools = [query_transactions, get_expense_value, calculate_profit],
    system_prompt = SYSTEM_PROMPT
)

def create_chat_history():
    """Start a new conversation: """
    return []

def ask_scout(chat_history, user_prompt):
    """
    Add the user prompt to the chat history, get the agent's response,
    add the response to the chat history (short-term memory) and return it.
    Also return the list of tools the agent used to answer.
    """
    # add the user prompt to the list of messages
    chat_history.append({"role": "user", "content": user_prompt})

    response = agent.invoke({"messages":chat_history})
    assistant_message = response["messages"][-1].content

    # find which tools the agent called for this question (in order)
    tools_used = []
    new_messages = response["messages"][len(chat_history):]
    for message in new_messages:
        if message.type == "ai":
            for tool_call in message.tool_calls:
                tools_used.append(tool_call["name"] + " " + str(tool_call["args"]))

    # add the response to the short-term memory
    chat_history.append({"role": "assistant", "content": assistant_message})

    return assistant_message, tools_used
