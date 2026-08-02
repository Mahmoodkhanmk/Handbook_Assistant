# Handbook Assistant

The **Handbook Assistant** is a Policy vs. General Q&A Agent built using **Streamlit**, **LangGraph**, and the **Groq API**. It intelligently classifies user questions as either policy-related or general knowledge. 

- **Policy Questions**: It retrieves information from the embedded EY Employee Policy Handbook using **FAISS** and **HuggingFace Embeddings** to provide an accurate, context-grounded answer (Retrieval-Augmented Generation / RAG).
- **General Questions**: It directly queries the Groq LLM to provide a general response without attempting to search the handbook.

## Setup Instructions

1. **Clone the repository** (or navigate to the directory):
   ```bash
   git clone https://github.com/Mahmoodkhanmk/Handbook_Assistant.git
   cd Handbook_Assistant
   ```

2. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: The first time you run the application, it will download the HuggingFace sentence transformer model.*

3. **Set up your Environment**:
   - Ensure you have a valid Groq API Key.
   - You can either input it directly in the Streamlit UI sidebar, or create a `.env` file in the root directory:
     ```env
     GROQ_API_KEY="your_groq_api_key_here"
     ```

4. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

5. **Interact with the Assistant**:
   - Ask a policy question: *"What is the laptop reimbursement policy?"*
   - Ask a general question: *"What is a fun fact about octopuses?"*
