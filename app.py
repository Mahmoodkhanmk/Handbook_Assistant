import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# Streamlit Page Config
st.set_page_config(page_title="Handbook Assistant", layout="wide")

# Load environment variables
load_dotenv()

# --- Sidebar ---
with st.sidebar:
    st.header("Configuration")
    st.write("Enter your API Key here if it's not set in the `.env` file.")
    api_key_input = st.text_input("Groq API Key", type="password", value=os.environ.get("GROQ_API_KEY", ""))
    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input

st.title("Handbook Assistant")

if not os.environ.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY") == "your_groq_api_key_here":
    st.warning("Please enter your Groq API Key in the sidebar to continue.")
    st.stop()

# Initialize Groq LLM
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# Handbook Data
handbook_text = """EY Employee Policy Handbook

1. Leave Policy
Employees are entitled to 24 annual paid leaves per calendar year, credited at the start of the year.
Unused leaves can be carried forward up to a maximum of 10 days into the next year.
Sick leave is capped at 12 days annually and requires a medical certificate for absences longer than 2 consecutive days.
Leave requests must be submitted through the HR portal at least 3 working days in advance, except in emergencies.

2. Travel Reimbursement
Employees can claim travel expenses for official business trips, including flights, trains, and local transport.
Taxi reimbursement is capped at Rs. 2000 per day for domestic travel.
International travel requires prior approval from the reporting manager and the finance department.
All reimbursement claims must be submitted with original receipts within 30 days of the trip.

3. Work From Home Policy
Employees may work remotely up to 3 days per week with manager approval.
Fully remote arrangements are evaluated case-by-case by HR and require director-level sign-off.
Employees working from home must be reachable during core hours, 10 AM to 4 PM local time.
A stable internet connection and a quiet workspace are expected for all remote work days.

4. Medical Insurance
Medical insurance covers employees and up to 4 dependents for expenses up to Rs. 5 lakhs per year.
Pre-existing conditions are covered from the first year of employment with no waiting period.
Employees can add or remove dependents during the annual open enrollment window in January.
Claims are processed through the designated insurance partner portal, with reimbursement in 7-10 working days.

5. Laptop and Equipment Policy
Employees are eligible for a laptop refresh every 4 years, or earlier if the device is faulty beyond repair.
Standard issue laptops come with 16GB RAM and 512GB SSD; upgrades require manager approval and budget sign-off.
Employees working from home can request a monitor, keyboard, and chair through the equipment request form.
All company equipment must be returned within 5 working days of exit.

6. Learning and Development Benefits
Employees receive yearly learning credits worth Rs. 20,000, usable for courses, certifications, and conferences.
Unused learning credits do not carry forward to the next year.
Internal mentorship programs are available and can be joined through the L&D portal.
Managers are expected to have a learning goal discussion with each report during quarterly reviews.

7. Probation Period
New employees are on probation for the first 6 months from their date of joining.
Probation can be extended by up to 3 months at the discretion of the manager, with HR notification.
Confirmation of employment happens automatically unless a formal extension or termination is issued.
During probation, employees are eligible for all benefits except the annual bonus.

8. Notice Period
The standard notice period for resignation is 60 days for all full-time employees.
Employees on probation have a shortened notice period of 15 days.
Buyout of the notice period is possible with mutual agreement between the employee and manager.
Absconding without serving notice results in forfeiture of the final settlement and relieving letter.

9. Code of Conduct
Employees are expected to maintain professionalism and respect in all workplace interactions.
Harassment, discrimination, or retaliation of any kind will result in disciplinary action, up to termination.
Conflicts of interest, including outside employment, must be disclosed to HR in writing.
Confidential company information must not be shared outside the organization, including after resignation.

10. Performance Reviews
Formal performance reviews are conducted twice a year, in April and October.
Reviews are based on goals set at the start of each cycle, agreed upon with the reporting manager.
Ratings range from "Needs Improvement" to "Exceptional," and directly influence the annual bonus and increment.
Employees can raise a review dispute within 10 days of receiving their rating, through the HR portal.

11. Parental Leave
Employees who give birth are entitled to 26 weeks of paid maternity leave.
The partner of an employee who gives birth, or an adoptive parent, is entitled to 2 weeks of paid paternity leave.
Parental leave can be split into two blocks within the first year after the child's birth or adoption.
Employees on parental leave continue to accrue annual leave during their time away.

12. Grievance Redressal
Employees can raise workplace grievances confidentially through the HR helpline or the online grievance portal.
All grievances are acknowledged within 2 working days and investigated within 15 working days.
Employees have the right to escalate unresolved grievances to the Ombudsperson.
Retaliation against an employee for raising a grievance in good faith is strictly prohibited.

13. Exit Process
Employees must complete a knowledge transfer plan with their manager before their last working day.
Full and final settlement, including any pending reimbursements, is processed within 45 days of exit.
Exit interviews are conducted by HR and are optional but strongly encouraged.
A relieving letter and experience certificate are issued within 7 working days of the last working day, provided all company assets have been returned."""

handbook_chunks = [chunk.strip() for chunk in handbook_text.split('\n\n') if chunk.strip()]

# Set up Vector Store
@st.cache_resource
def setup_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_texts(handbook_chunks, embedding=embedding_model)

vectorstore = setup_vectorstore()

def retrieve(query: str, k: int = 2):
    results = vectorstore.similarity_search(query, k=k)
    return [r.page_content for r in results]

# State definition
class HandbookState(TypedDict):
    question: str
    category: str
    context: str
    answer: str

CLASSIFY_PROMPT = """Classify the user's question as exactly one word:
either "policy" or "general".

policy = questions about company rules, leave, expenses, equipment,
         benefits, conduct, or HR processes.
general = anything else (small talk, general knowledge, unrelated topics).

Examples:
Question: How many paid leave days do I get per year?
Answer: policy

Question: What's a good recipe for banana bread?
Answer: general

Question: Can I expense a client dinner?
Answer: policy

Question: What's a fun fact about octopuses?
Answer: general

Now classify this question. Answer with exactly one word, nothing else.
Question: {question}
Answer:"""

def classify_question(question: str) -> str:
    prompt = CLASSIFY_PROMPT.format(question=question)
    response = llm.invoke(prompt).content.strip().lower()
    return "policy" if "policy" in response else "general"

# LangGraph Nodes
def router_node(state: HandbookState):
    category = classify_question(state["question"])
    return {"category": category}

def rag_node(state: HandbookState):
    chunks = retrieve(state["question"], k=2)
    context = "\n".join(chunks)
    prompt = f"""Answer the question using ONLY the context below. Be concise.

Context:
{context}

Question: {state['question']}
Answer:"""
    answer = llm.invoke(prompt).content
    return {"context": context, "answer": answer}

def general_node(state: HandbookState):
    answer = llm.invoke(state["question"]).content
    return {"context": "(no retrieval -- general question)", "answer": answer}

def route_decision(state: HandbookState) -> str:
    return "rag_node" if state["category"] == "policy" else "general_node"

# Build Graph
builder = StateGraph(HandbookState)
builder.add_node("router", router_node)
builder.add_node("rag_node", rag_node)
builder.add_node("general_node", general_node)

builder.add_edge(START, "router")
builder.add_conditional_edges("router", route_decision, ["rag_node", "general_node"])
builder.add_edge("rag_node", END)
builder.add_edge("general_node", END)

handbook_agent = builder.compile()

# --- Main Chat UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about the handbook..."):
    # Add user message to state and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Process and get AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = handbook_agent.invoke({"question": prompt})
            
            # Combine the thought process and the answer
            thought_process = f"**Route:** {result['category'].capitalize()}"
            if result.get('context') and result['category'] == 'policy':
                thought_process += f"\n\n**Retrieved Context:**\n{result['context']}"
            
            with st.expander("Agent Thought Process"):
                st.markdown(thought_process)
            
            st.markdown(result['answer'])
    
    st.session_state.messages.append({"role": "assistant", "content": result['answer']})
