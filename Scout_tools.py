import pandas as pd
from langchain.tools import tool
import sqlite3

def lookup_expense(name):
    """Plain helper (not a tool): return the expense for a country, or None if not found.
    Matching ignores upper/lower case and extra spaces, and 'UK' means 'United Kingdom'."""
    data = pd.read_csv("tool_files/The Keepsake Expenses.csv")
    name = name.strip().lower()
    if name in ("uk", "u.k.", "great britain", "britain"):
        name = "united kingdom"
    match = data[data['country'].str.lower() == name]
    if match.empty:
        return None
    return float(match['expenses'].iloc[0])

@tool
def get_expense_value(country):
    """
    Use this tool when the user asks for the expenses of the company for ONE specific
    country. The result is a number with no currency stated in the data.
    Do NOT call this tool twice to add two countries together: use combine_expenses.
    """
    print("The agent is using get_expense_value tool, country =", country)
    value = lookup_expense(country)
    if value is None:
        return f"Invalid country name {country}"
    return value

@tool
def combine_expenses(country1, country2):
    """
    Use this tool ONLY when asked to combine expenses for EXACTLY two countries.
    ALWAYS use this tool when asked to add expenses for two countries.
    NEVER do your own addition without using the tool.
    The result is a number with no currency stated in the data.
    """
    print("The agent is using combine_expenses tool, countries =", country1, country2)
    value1 = lookup_expense(country1)
    value2 = lookup_expense(country2)
    if value1 is None:
        return f"Invalid country name {country1}"
    if value2 is None:
        return f"Invalid country name {country2}"
    return value1 + value2

@tool
def sum_expenses(countries: list[str]):
    """
    Use this tool to add up expenses for THREE OR MORE countries.
    Pass all the country names as a list. NEVER do your own addition.
    The result is a number with no currency stated in the data.
    """
    print("The agent is using sum_expenses tool, countries =", countries)
    total = 0.0
    for c in countries:
        value = lookup_expense(c)
        if value is None:
            return f"Invalid country name {c}"
        total += value
    return total

@tool
def query_transactions(sql_query: str):
    """
    Use this tool when the user asks questions that require querying transaction data.
    The tool executes a SQLite query on the company database and returns the results.
    The database has one table called raw_transactions with these columns:
    - InvoiceNo (TEXT)
    - StockCode (TEXT)
    - Description (TEXT)
    - Quantity (INTEGER)
    - InvoiceDate (TIMESTAMP)
    - UnitPrice (REAL)
    - CustomerID (REAL)
    - Country (TEXT)
    - LineRevenue (REAL)
    Only SELECT queries are allowed.
    """
    print("The agent is using query_transactions tool")
    print(sql_query)

    # do not allow the agent to execute queries that don't start with SELECT
    if not sql_query.strip().upper().startswith("SELECT"):
        return "Only SELECT queries are allowed."

    # connect to the database
    conn = sqlite3.connect("tool_files/company.db")
    try:
        # execute the query and save the result as a dataframe
        df = pd.read_sql_query(sql_query, conn)
        return df.to_string(index=False)
    # if executing the query returns error this Exception code will
    # tell the LLM that the query was wrong but the Agent will not break
    except Exception as e:
        return f"Query error: {str(e)}"
    finally:
        conn.close() # close the connection to the database
