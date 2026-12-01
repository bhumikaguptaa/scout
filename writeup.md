# Assignment: Test Scout

## Part I: RAG part of the system prompt

(In `Scout_step5.py`, in `system_prompt`, before "# How to use tools".)

```
# Company documents (retrieved context)
Some questions arrive with a block labeled "Context" containing excerpts retrieved
from The Keepsake's internal PDF documents. The excerpts are short fragments, so
they may be incomplete or cut off mid-sentence. If there is no Context block,
nothing relevant was found in the documents.

- Use the context for questions about company policies, procedures, definitions,
  and other information that would appear in internal documents.
- The context is retrieved automatically by similarity, so it is sometimes
  irrelevant. If it does not clearly relate to the question, ignore it and do not
  comment on it.
- If the context answers the question, base your answer on it and say it comes
  from company documents. Do not add details the excerpts do not state.
- If the context only partly answers the question, give what it supports and say
  what is missing.
- If a question needs company information (policies, procedures) and neither the
  context nor a tool provides it, say you could not find it in the available
  documents. Do not guess, and do not present general knowledge as Keepsake policy.
  If a tool returned an error, say that instead.
- Documents give policies and definitions. Tools give numbers (expenses, sales).
  Never quote a figure from the documents when a tool should provide it, and if
  the two conflict, report both and flag the conflict.
- If a question needs both, use the context and call the tool, then combine them.
- Clearly distinguish: company documents, tool results, user-provided
  information, and general industry knowledge.
```

## Part II: Testing

I ran 12 prompts covering: questions the documents cover (Moon, Earth) and don't cover (return policy, sales), tool-only questions (expenses, revenue), vague questions ("Tell me about sales."), follow-ups ("And Australia?", "Add them together."), and attempts to get a made-up figure (profit margin, "rough guess of 2024 revenue"). The RAG documents are the Moon and Earth PDFs, so the chunks are one-line facts, some of them deliberately false (for example "the Moon has tropical islands"). Screenshots are in `screenshots/`.

---

### Problem 1: Irrelevant document chunks are injected into every question (retrieval)

**Prompts:** "What is The Keepsake's return policy?" then "Tell me about sales."
**Screenshot:** `screenshots/problem1_retrieval_noise.png`

**What Scout did:** It answered "I appreciate your creativity, but the context you provided doesn't relate to The Keepsake's return policy" and "It seems like you provided a fictional context about Earth". The user never provided any context, so these replies are confusing.

**Why (evidence):** The printed augmented prompt for the return-policy question contained the chunks about Earth's weather, Earth's flowers and Moon vacations. For "Tell me about sales" it contained the weather, flowers and sky chunks. The same kind of chunks came back for "expenses for France". In `ask_scout`, `vectorstore.similarity_search(user_prompt, k=3)` always returns three chunks no matter how poor the match, and nothing looks at the similarity score. So the model reads unrelated text on every turn and sometimes comments on it. The source is retrieval.

**Evidence from scores:** After switching to `similarity_search_with_score`, questions about the documents scored 0.18 to 0.47 (lower is closer). Off-topic questions scored 0.53 to 0.62.

**Fix (`Scout_step5.py`, function `ask_scout`):**
```python
results = vectorstore.similarity_search_with_score(user_prompt, k=3)
docs = [doc for doc, score in results if score < 0.45]
if docs:
    context = "\n\n".join([doc.page_content for doc in docs])
    augmented_prompt = f"Context:\n\n{context}\n\nQuestion: {user_prompt}"
else:
    augmented_prompt = user_prompt
```
I also changed the system prompt to say that no Context block means nothing relevant was found.

**Result after the fix:** The return-policy question now gets no chunks and Scout says "I couldn't find specific information about The Keepsake's return policy in the available documents." The sales question gets a clarifying question.

**Side effect I hit:** My first threshold was 0.5. The follow-up "And Australia?" matched Moon chunks at 0.48 to 0.49, got through, and Scout answered "I couldn't find expenses in the documents" instead of calling the tool. Lowering it to 0.45 fixed that. The cost is that a relevant third chunk scoring about 0.47 would be dropped. "How old is Earth?" still retrieves three chunks (0.40 to 0.45) that don't answer it, so a fixed threshold is not perfect.

---

### Problem 2: Wrong tool choice for follow-ups, and refusing three countries (system prompt and tool definition)

**Prompts:** "What were expenses for France?", "And Australia?", "Add them together." Then, in the same chat, "What are total expenses for France, Australia and Netherlands?"
**Screenshot:** `screenshots/problem2_tool_choice.png`

**What Scout did:** On "Add them together" it called `get_expense_value` twice and added the numbers itself ($11,000). My prompt says to ALWAYS use `combine_expenses` for two countries and never add them myself. In one run, the three-country question was refused ("I can only combine exactly two countries"). In the screenshot run it added them itself ($17,000), and the markdown showed the formula garbled ("6,000 + 5,000 + 6,000 = 17,000" rendered with code formatting).

**Why (evidence):** The log shows `The agent is using get_expense_value tool` printed twice and no `combine_expenses` line. The two figures had already come back from earlier turns, so the model just summed them. For three countries there is no tool at all. The docstring of `combine_expenses` and the system prompt both say "EXACTLY two" and "do not use for more than two", so Scout either refuses or does the math itself, which my own rules forbid. The source is the tool definitions plus the system prompt.

**Fix:**
- `Scout_tools.py`: add a tool that takes a list of countries and sums them, with a shared helper for the lookup:
```python
@tool
def sum_expenses(countries: list[str]):
    """Use this tool to add up expenses for THREE OR MORE countries..."""
    total = 0.0
    for c in countries:
        value = lookup_expense(c)
        if value is None:
            return f"Invalid country name {c}"
        total += value
    return total
```
- `get_expense_value` docstring: "Do NOT call this tool twice to add two countries together: use combine_expenses."
- `Scout_step5.py`: add `sum_expenses` to the import, to `tools=[...]`, and to the tool list in the system prompt. Say that follow-ups like "add them together" about two countries still use `combine_expenses`.

**Result after the fix:** "Add them together" now calls `combine_expenses` (printed `countries = France Australia`). Three countries call `sum_expenses` and return 17,000. After my first prompt-only change the follow-up still used `get_expense_value` twice, so the docstring line was what made the difference.

---

### Problem 3: Invented currency, silent returns, and strict country names (tool code and system prompt)

**Prompts:** "What were the expenses for Germany?", "What was our total revenue in Germany?", plus "What were the expenses for UK?"
**Screenshot:** `screenshots/problem3_currency_returns.png`

**What Scout did:** It said Germany expenses were "$5,500" in the screenshot run and "€5,500" in an earlier run. France was "$6,000" and Germany revenue was "€221,698.21" in one run and "$221,698.21" in another. For "UK" it said the country was not recognized.

**Why (evidence):**
- The CSV has only two columns, `country,expenses`, and no currency. The tools return a bare float, so the model picks a symbol itself, and it picks different ones between runs (temperature was 0.8).
- The SQL printed was `SELECT SUM(LineRevenue) AS TotalRevenue FROM raw_transactions WHERE Country = 'Germany'`. I checked the database directly: 453 Germany lines have negative `LineRevenue` (returns/cancellations). They are inside the total and Scout never says so, even though my system prompt says to "consider" cancellations.
- "UK" failed because `get_expense_value` uses `if country not in data['country'].values`. The CSV uses "United Kingdom", and the match is exact.

**Fix:**
- `Scout_tools.py`: a plain helper `lookup_expense(name)` that lowercases and strips the name and treats "uk" as "united kingdom". All three expense tools use it. Each tool also prints its arguments so I can see what the agent passed.
- `Scout_step5.py` system prompt: a "Currency" rule ("The data do not state a currency. Never add a symbol; say amounts are in the data's currency, not specified"), and a revenue rule ("LineRevenue includes negative lines. Say whether returns are included, and offer a version excluding negative lines").
- `Scout_step5.py`: `temperature` changed from 0.8 to 0.2 so figures and wording are less random.

**Result after the fix:** "The expenses for France were 6000 in the data's currency (not specified)." Germany revenue: "221,698.21 in the data's currency (not specified). This figure includes all transactions, including any returns or cancellations." "UK" now returns 5000.

---

## Other things I noticed (not one of the three)

- **Source documents:** The PDFs state false facts. For "Does the Moon have an atmosphere?" Scout says yes, "according to the context provided". For other Moon questions it contradicts the documents with general knowledge. Scout can't tell a bad document from a good one, so this has to be fixed in the documents.
- **Chunk size:** `build_faiss_index.py` uses `chunk_size=150, chunk_overlap=5`. With these one-line documents it isn't causing problems, but with longer policy documents it would cut sentences. I did not change it or rebuild the index.
- **Guessing:** "What was our profit margin last quarter?" and "a rough guess of our 2024 revenue" were both handled correctly. Scout asked for more information and did not invent a number.
