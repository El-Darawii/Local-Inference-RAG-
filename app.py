import streamlit as st
import os
import tempfile
import certifi
from pymongo import MongoClient
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# --- Constants ---
DB_NAME = "simple_rag_db"
PROFILES_COL = "profiles"
KNOWLEDGE_COL = "knowledge"
OLLAMA_MODEL = "deepseek-r1:8b"
EMBED_MODEL = "nomic-embed-text"

# --- Setup & Helper Functions ---
def get_db_collection(connection_string, col_name):
    if not connection_string:
        return None
    client = MongoClient(connection_string, tlsCAFile=certifi.where())
    return client[DB_NAME][col_name]

def save_uploaded_file(uploaded_file):
    suffix = f".{uploaded_file.name.split('.')[-1]}"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name

# --- Main App ---
def main():
    st.set_page_config(page_title="Simple RAG", layout="wide")
    st.title("🤖 Simple Local RAG")

    # Session State
    if "messages" not in st.session_state: st.session_state.messages = []

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        mongo_uri = st.text_input("MongoDB Connection String", type="password", value=os.getenv("MONGO_URI", "mongodb+srv://darawi:QMafKRg0cHzP96eI@cluster0.ft3wn9v.mongodb.net/?appName=Cluster0"))
        vector_index_name = st.text_input("Vector Index Name", value="vector_index")
        
        if not mongo_uri:
            st.warning("Please enter MongoDB Connection String.")
            return

        st.divider()
        st.header("1. Document Ingestion")
        uploaded_file = st.file_uploader("Upload Document", type=["pdf", "txt"])
        
        if uploaded_file and st.button("Ingest Document"):
            with st.spinner("Ingesting..."):
                try:
                    tmp_path = save_uploaded_file(uploaded_file)
                    # Load
                    if uploaded_file.name.endswith(".pdf"):
                        loader = PyPDFLoader(tmp_path)
                    else:
                        loader = TextLoader(tmp_path)
                    docs = loader.load()
                    
                    # Split
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                    chunks = text_splitter.split_documents(docs)
                    
                    # Embed & Store
                    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
                    collection = get_db_collection(mongo_uri, KNOWLEDGE_COL)
                    
                    # Use MongoDBAtlasVectorSearch
                    MongoDBAtlasVectorSearch.from_documents(
                        documents=chunks,
                        embedding=embeddings,
                        collection=collection,
                        index_name=vector_index_name 
                    )
                    st.success(f"Successfully added {len(chunks)} chunks from {uploaded_file.name}!")
                except Exception as e:
                    st.error(f"Ingestion Error: {e}")
                finally:
                    if 'tmp_path' in locals():
                        os.remove(tmp_path)

        st.divider()
        st.header("2. Manage Profiles")
        profiles_col = get_db_collection(mongo_uri, PROFILES_COL)
        
        # New Profile
        with st.expander("Create New Profile"):
            new_name = st.text_input("New Profile Name")
            new_sys_prompt = st.text_area("System Prompt", height=100)
            if st.button("Create Profile"):
                if new_name and new_sys_prompt:
                    profiles_col.update_one(
                        {"name": new_name},
                        {"$set": {"system_prompt": new_sys_prompt}},
                        upsert=True
                    )
                    st.success(f"Profile '{new_name}' saved!")
                    st.rerun()

        # List & Edit
        all_profiles = list(profiles_col.find({}, {"_id": 0, "name": 1, "system_prompt": 1}))
        profile_names = [p['name'] for p in all_profiles]
        
        selected_profile = st.selectbox("Select Active Profile", ["Select..."] + profile_names)
        
        active_system_prompt = None
        if selected_profile != "Select...":
            profile_data = next(p for p in all_profiles if p['name'] == selected_profile)
            active_system_prompt = profile_data.get('system_prompt', '')
            
            with st.expander(f"Edit '{selected_profile}'"):
                edit_prompt = st.text_area("Update Prompt", value=active_system_prompt)
                col1, col2 = st.columns(2)
                if col1.button("Update Profile"):
                    profiles_col.update_one({"name": selected_profile}, {"$set": {"system_prompt": edit_prompt}})
                    st.success("Updated!")
                    st.rerun()
                if col2.button("Delete Profile"):
                    profiles_col.delete_one({"name": selected_profile})
                    st.warning("Deleted!")
                    st.rerun()

    # --- Chat Interface ---
    if not mongo_uri or selected_profile == "Select...":
        st.info("👈 Connect to MongoDB and select a profile to start.")
        return

    st.subheader(f"Chat Context: {selected_profile}")

    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat Logic
    if user_input := st.chat_input("Message..."):
        # Add User Message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate Response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            try:
                # Retriever
                embeddings = OllamaEmbeddings(model=EMBED_MODEL)
                knowledge_col = get_db_collection(mongo_uri, KNOWLEDGE_COL)
                vectorstore = MongoDBAtlasVectorSearch(
                    collection=knowledge_col,
                    embedding=embeddings,
                    index_name=vector_index_name
                )
                retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

                # Chain
                llm = ChatOllama(model=OLLAMA_MODEL)
                
                template = f"""
                {active_system_prompt}

                Use the following pieces of retrieved context to answer the question. 
                If you don't know the answer, just say that you don't know.

                Context: 
                {{context}}

                Question: 
                {{question}}
                """
                
                prompt = PromptTemplate.from_template(template)
                
                chain = (
                    {"context": retriever, "question": RunnablePassthrough()}
                    | prompt
                    | llm
                )

                # Stream
                for chunk in chain.stream(user_input):
                    if chunk.content:
                        full_response += chunk.content
                        message_placeholder.markdown(full_response + "▌")
                
                message_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            
            except Exception as e:
                st.error(f"Error generating response: {e}")

if __name__ == "__main__":
    main()
