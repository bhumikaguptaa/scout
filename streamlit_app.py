#pip install streamlit
import streamlit as st
from agent_logic import get_initial_history, get_response

st.title("Scout - Keepsake Business Analyst")
st.image("images/the_keepsake.svg")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = get_initial_history()

for message in st.session_state.chat_history:
    if message["role"] != "system":
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

user_prompt = st.chat_input("Ask Scout a question")

if user_prompt:
    with st.chat_message("user"):
        st.markdown(user_prompt)

    assistant_message = get_response(st.session_state.chat_history, user_prompt)

    with st.chat_message("assistant"):
        st.markdown(assistant_message)
