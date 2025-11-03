import os
import json
from datetime import date
from dotenv import load_dotenv

# Chargement des variables d'environnement depuis .env
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
import streamlit as st
from langchain.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import LLMChain, RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# Import analytics dashboard
from dashboard import show_analytics_dashboard, save_claim_analysis, init_database

# ---------------------------
# FEW-SHOT EXAMPLES
# ---------------------------
examples = [
    {
        "claim_id": "CLM001",
        "claimant_name": "John Doe",
        "claim_amount": 5200,
        "incident_date": "2024-01-15",
        "claim_date": "2024-01-16",
        "incident_type": "Car Accident",
        "description": "Rear-ended at a traffic light, bumper and trunk damage",
        "previous_claims": 1,
        "incident_severity": "Minor",
        "report_delay_days": 1,
        "police_report_filed": True,
        "supporting_documents_provided": True,
        "suspicious_activity_flag": False,
        "analysis": """LEGITIMATE - Immediate filing (1-day delay), supporting documents provided, police report filed, reasonable claim amount for a minor accident, and only one previous claim."""
    },
    {
        "claim_id": "CLM002",
        "claimant_name": "Jane Smith",
        "claim_amount": 25000,
        "incident_date": "2024-02-01",
        "claim_date": "2024-03-15",
        "incident_type": "Home Fire",
        "description": "Kitchen fire destroyed all belongings, no fire department report",
        "previous_claims": 8,
        "incident_severity": "Severe",
        "report_delay_days": 42,
        "police_report_filed": False,
        "supporting_documents_provided": False,
        "suspicious_activity_flag": True,
        "analysis": """FRAUDULENT - Excessive prior claims (8 in 2 years), large delay in reporting (42 days), no documentation or official report, extremely high claim value. Pattern strongly suggests organized fraud."""
    },
    {
        "claim_id": "CLM003",
        "claimant_name": "Bob Johnson",
        "claim_amount": 14500,
        "incident_date": "2024-03-10",
        "claim_date": "2024-03-10",
        "incident_type": "Medical",
        "description": "Appendicitis surgery with post-op infection",
        "previous_claims": 0,
        "incident_severity": "Moderate",
        "report_delay_days": 0,
        "police_report_filed": False,
        "supporting_documents_provided": True,
        "suspicious_activity_flag": False,
        "analysis": """LEGITIMATE - Medical emergency, no delay in filing, no previous claims, proper documentation from hospital."""
    },
    {
        "claim_id": "CLM004",
        "claimant_name": "Alice Brown",
        "claim_amount": 48000,
        "incident_date": "2024-04-01",
        "claim_date": "2024-04-10",
        "incident_type": "Jewelry Theft",
        "description": "Claims all jewelry stolen during vacation but cannot provide receipts or police report",
        "previous_claims": 4,
        "incident_severity": "Major",
        "report_delay_days": 9,
        "police_report_filed": False,
        "supporting_documents_provided": False,
        "suspicious_activity_flag": True,
        "analysis": """FRAUDULENT - Multiple prior theft-related claims, no police report or receipts, high-value claim, and delay in reporting. Consistent with opportunistic fraud pattern."""
    },
    {
        "claim_id": "CLM005",
        "claimant_name": "David Lee",
        "claim_amount": 9000,
        "incident_date": "2024-05-05",
        "claim_date": "2024-05-06",
        "incident_type": "Property Damage",
        "description": "Storm damaged roof shingles and backyard fence",
        "previous_claims": 2,
        "incident_severity": "Moderate",
        "report_delay_days": 1,
        "police_report_filed": True,
        "supporting_documents_provided": True,
        "suspicious_activity_flag": False,
        "analysis": """LEGITIMATE - Reasonable claim size, verified storm event, timely filing, documentation provided."""
    }
]

# ---------------------------
# PROMPT SETUP
# ---------------------------
example_template = """
Claim ID: {claim_id}
Claimant: {claimant_name}
Amount: ${claim_amount}
Incident Date: {incident_date}
Claim Filed Date: {claim_date}
Type: {incident_type}
Description: {description}
Previous Claims: {previous_claims}
Incident Severity: {incident_severity}
Days Between Incident and Report: {report_delay_days}
Police Report Filed: {police_report_filed}
Supporting Documents Provided: {supporting_documents_provided}
Suspicious Activity Flag: {suspicious_activity_flag}

Analysis: {analysis}
"""

example_prompt = PromptTemplate(
    input_variables=[
        "claim_id", "claimant_name", "claim_amount", "incident_date", "claim_date",
        "incident_type", "description", "previous_claims", "incident_severity",
        "report_delay_days", "police_report_filed", "supporting_documents_provided",
        "suspicious_activity_flag", "analysis"
    ],
    template=example_template
)

prefix = """You are a senior insurance fraud investigator.
Analyze each claim carefully and determine if it is **LEGITIMATE**, or **FRAUDULENT**.

**Fraud indicators to consider:**
1. Many prior claims or similar patterns
2. Long delay between incident and report
3. Claim amount too high for the severity
4. Missing police or supporting documentation
5. Inconsistent or vague descriptions
6. Suspicious activity flags

**Instructions:**
- Reason step-by-step.
- End with: `Final Decision: LEGITIMATE`, `Final Decision: FRAUDULENT`.

Here are some examples:
"""

suffix = """
Now analyze this new claim:

Claim ID: {claim_id}
Claimant: {claimant_name}
Amount: ${claim_amount}
Incident Date: {incident_date}
Claim Filed Date: {claim_date}
Type: {incident_type}
Description: {description}
Previous Claims: {previous_claims}
Incident Severity: {incident_severity}
Days Between Incident and Report: {report_delay_days}
Police Report Filed: {police_report_filed}
Supporting Documents Provided: {supporting_documents_provided}
Suspicious Activity Flag: {suspicious_activity_flag}

Analysis:"""

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix=prefix,
    suffix=suffix,
    input_variables=[
        "claim_id", "claimant_name", "claim_amount", "incident_date", "claim_date",
        "incident_type", "description", "previous_claims", "incident_severity",
        "report_delay_days", "police_report_filed", "supporting_documents_provided",
        "suspicious_activity_flag"
    ],
    example_separator="\n---\n"
)

# ---------------------------
# CONFIGURATION
# ---------------------------
PDF_FILE_NAME = "policy.pdf"  # Change this to your PDF file name

# ---------------------------
# RAG FUNCTIONS
# ---------------------------
@st.cache_resource
def load_and_process_pdf(pdf_path, api_key, _embedding_model="text-embedding-3-small"):
    """Load single PDF and create FAISS vector store - treating PDF as a single document"""
    
    if not os.path.exists(pdf_path):
        st.error(f"❌ PDF file not found: {pdf_path}")
        return None
    
    try:
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        
        # Combine all pages into a single document
        combined_text = "\n\n".join([page.page_content for page in pages])
        doc = Document(
            page_content=combined_text,
            metadata={"source": pdf_path, "document_name": os.path.basename(pdf_path)}
        )
        
        # Create embeddings using OpenRouter
        embeddings = OpenAIEmbeddings(
            model=_embedding_model,
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1"
        )
        
        # Create FAISS vector store
        vectorstore = FAISS.from_documents([doc], embeddings)
        
        return vectorstore
        
    except Exception as e:
        st.error(f"Error loading PDF: {e}")
        return None

def create_rag_chain(vectorstore, api_key, model_name="qwen/qwen3-235b-a22b-2507"):
    """Create a RAG chain for question answering"""
    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    
    return qa_chain

# ---------------------------
# LLM FUNCTION
# ---------------------------
def analyze_claim(claim_data, api_key, model_name="qwen/qwen3-235b-a22b-2507"):
    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3
    )
    chain = LLMChain(llm=llm, prompt=few_shot_prompt)
    result = chain.run(**claim_data)
    return result

# ---------------------------
# HELPER FUNCTION TO EXTRACT DECISION
# ---------------------------
def extract_fraud_decision(analysis_text):
    """Extract FRAUDULENT or LEGITIMATE from analysis"""
    if "FRAUDULENT" in analysis_text.upper():
        return "FRAUDULENT"
    elif "LEGITIMATE" in analysis_text.upper():
        return "LEGITIMATE"
    else:
        return "UNKNOWN"

# ---------------------------
# STREAMLIT APP
# ---------------------------
def main():
    st.set_page_config(page_title="Insurance Fraud Detection", page_icon="🔍", layout="wide")

    # Initialize database
    init_database()

    st.title("🔍 Insurance Claim Fraud Detection System")
    st.markdown("### Few-Shot LangChain + OpenRouter-based AI Fraud Analysis with RAG Chatbot & Analytics")

    with st.sidebar:
        st.header("⚙️ Configuration")
        api_key = st.text_input("OpenRouter API Key", value=OPENROUTER_API_KEY, type="password")
        model_name = st.text_input("Model Name", value="qwen/qwen3-235b-a22b-2507")
        embedding_model = st.text_input("Embedding Model", value="text-embedding-3-small")

    # Initialize session state for vector store and chat history
    if 'vectorstore' not in st.session_state:
        st.session_state.vectorstore = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    # Load PDF automatically on startup
    if st.session_state.vectorstore is None and api_key:
        if os.path.exists(PDF_FILE_NAME):
            with st.spinner(f"Loading and embedding {PDF_FILE_NAME}..."):
                try:
                   st.session_state.vectorstore = load_and_process_pdf(PDF_FILE_NAME, api_key, embedding_model)
                except Exception as e:
                    st.error('error in creating vector store : ',e)

                if st.session_state.vectorstore:
                    st.sidebar.success(f"✅ Loaded and embedded: {PDF_FILE_NAME}")

    # Main navigation with all three tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Single Claim Analysis", "📊 Batch Analysis", "💬 Insurance Chatbot", "📈 Analytics Dashboard"])

    # --- SINGLE CLAIM ---
    with tab1:
        st.subheader("Enter Claim Details")

        col1, col2 = st.columns(2)
        with col1:
            claim_id = st.text_input("Claim ID", value="CLM1001")
            claimant_name = st.text_input("Claimant Name", value="Sarah Wilson")
            claim_amount = st.number_input("Claim Amount ($)", min_value=0, value=10000)
            incident_date = st.date_input("Incident Date", value=date(2024, 6, 1))
            claim_date = st.date_input("Claim Filed Date", value=date(2024, 6, 3))
            previous_claims = st.number_input("Number of Previous Claims", min_value=0, value=0)
            city = st.text_input("City", value="New York")

        with col2:
            incident_type = st.selectbox(
                "Incident Type",
                ["Car Accident", "Home Fire", "Medical", "Jewelry Theft", "Property Damage", "Other"]
            )
            incident_severity = st.selectbox("Incident Severity", ["Minor", "Moderate", "Major", "Severe"])
            police_report_filed = st.checkbox("Police Report Filed", value=False)
            supporting_documents_provided = st.checkbox("Supporting Documents Provided", value=True)
            suspicious_activity_flag = st.checkbox("Suspicious Activity Flag", value=False)
            description = st.text_area("Description", value="Slipped and fell in grocery store parking lot")

        # Auto compute delay
        report_delay_days = abs((claim_date - incident_date).days)

        if st.button("🔍 Analyze Claim", type="primary"):
            if not api_key:
                st.error("⚠️ Please enter your OpenRouter API key in the sidebar")
            else:
                with st.spinner("Analyzing claim..."):
                    claim_data = {
                        "claim_id": claim_id,
                        "claimant_name": claimant_name,
                        "claim_amount": claim_amount,
                        "incident_date": str(incident_date),
                        "claim_date": str(claim_date),
                        "incident_type": incident_type,
                        "description": description,
                        "previous_claims": previous_claims,
                        "incident_severity": incident_severity,
                        "report_delay_days": report_delay_days,
                        "police_report_filed": police_report_filed,
                        "supporting_documents_provided": supporting_documents_provided,
                        "suspicious_activity_flag": suspicious_activity_flag
                    }
                    try:
                        result = analyze_claim(claim_data, api_key, model_name)
                        
                        # Extract decision
                        fraud_decision = extract_fraud_decision(result)
                        
                        # Save to database
                        save_claim_analysis(claim_data, result, fraud_decision, city)
                        
                        st.markdown("---")
                        st.subheader("📋 Analysis Result")
                        if "FRAUDULENT" in result.upper():
                            st.error("🚨 **FRAUDULENT CLAIM DETECTED**")
                        elif "SUSPICIOUS" in result.upper():
                            st.warning("⚠️ **SUSPICIOUS CLAIM — Requires Review**")
                        else:
                            st.success("✅ **LEGITIMATE CLAIM**")
                        st.markdown(result)
                        st.success("✅ Analysis saved to database! Check the Analytics Dashboard for updated insights.")
                        
                    except Exception as e:
                        st.error(f"Error analyzing claim: {e}")

    # --- BATCH ANALYSIS ---
    with tab2:
        st.subheader("Batch Analysis")
        uploaded_file = st.file_uploader("Upload JSON file containing multiple claims", type=["json"])

        if uploaded_file:
            try:
                claims_data = json.load(uploaded_file)
                st.success(f"✅ Loaded {len(claims_data)} claims.")
                if st.button("🔍 Analyze All Claims", type="primary"):
                    if not api_key:
                        st.error("⚠️ Please enter your OpenRouter API key in the sidebar")
                    else:
                        results = []
                        progress = st.progress(0)
                        for idx, claim in enumerate(claims_data):
                            with st.spinner(f"Analyzing claim {idx + 1}/{len(claims_data)}..."):
                                result = analyze_claim(claim, api_key, model_name)
                                fraud_decision = extract_fraud_decision(result)
                                city = claim.get('city', 'Unknown')
                                
                                # Save to database
                                save_claim_analysis(claim, result, fraud_decision, city)
                                
                                results.append({
                                    "claim_id": claim["claim_id"],
                                    "claimant_name": claim["claimant_name"],
                                    "city": city,
                                    "decision": fraud_decision,
                                    "analysis": result
                                })
                                progress.progress((idx + 1) / len(claims_data))
                        st.markdown("---")
                        st.subheader("📊 Batch Results")
                        
                        # Summary metrics
                        total = len(results)
                        fraudulent = sum(1 for r in results if r['decision'] == 'FRAUDULENT')
                        legitimate = sum(1 for r in results if r['decision'] == 'LEGITIMATE')
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Analyzed", total)
                        with col2:
                            st.metric("Fraudulent", fraudulent, delta=f"{fraudulent/total*100:.1f}%" if total > 0 else "0%", delta_color="inverse")
                        with col3:
                            st.metric("Legitimate", legitimate)
                        
                        st.info("✅ All analyses saved to database. View detailed insights in the Analytics Dashboard tab.")
                        
                        for res in results:
                            with st.expander(f"Claim {res['claim_id']} - {res['claimant_name']} ({res['city']}) - {res['decision']}"):
                                st.markdown(res["analysis"])
            except Exception as e:
                st.error(f"Error reading file: {e}")

        with st.expander("📄 View Sample JSON Format"):
            sample_json = [
                {
                    "claim_id": "CLM006",
                    "claimant_name": "Mike Davis",
                    "claim_amount": 8000,
                    "incident_date": "2024-05-01",
                    "claim_date": "2024-05-03",
                    "incident_type": "Car Accident",
                    "description": "Fender bender in parking lot",
                    "previous_claims": 2,
                    "incident_severity": "Minor",
                    "report_delay_days": 2,
                    "police_report_filed": True,
                    "supporting_documents_provided": True,
                    "suspicious_activity_flag": False,
                    "city": "Chicago"
                }
            ]
            st.json(sample_json)

    # --- INSURANCE CHATBOT (RAG) ---
    with tab3:
        st.subheader("💬 Insurance Policy Chatbot")
        st.markdown("Ask questions about your insurance policies and documents")

        if st.session_state.vectorstore is None:
            st.info(f"📚 Place your PDF file named '{PDF_FILE_NAME}' in the same directory as this script and restart the app")
        else:
            st.success(f"✅ Vector database ready with {PDF_FILE_NAME}")
            
            # Chat interface
            st.markdown("---")
            
            # Display chat history
            for i, (question, answer) in enumerate(st.session_state.chat_history):
                with st.chat_message("user"):
                    st.write(question)
                with st.chat_message("assistant"):
                    st.write(answer)
            
            # User input
            user_question = st.chat_input("Ask a question about your insurance policies...")
            
            if user_question:
                if not api_key:
                    st.error("⚠️ Please enter your OpenRouter API key in the sidebar")
                else:
                    # Display user question
                    with st.chat_message("user"):
                        st.write(user_question)
                    
                    # Generate answer
                    with st.chat_message("assistant"):
                        with st.spinner("Thinking..."):
                            try:
                                qa_chain = create_rag_chain(st.session_state.vectorstore, api_key, model_name)
                                response = qa_chain({"query": user_question})
                                
                                answer = response['result']
                                source_docs = response['source_documents']
                                
                                st.write(answer)
                                
                                # Show sources
                                if source_docs:
                                    with st.expander("📄 Sources"):
                                        for doc in source_docs:
                                            st.markdown(f"**{doc.metadata.get('document_name', 'Unknown')}**")
                                            st.markdown(f"_{doc.page_content[:300]}..._")
                                            st.markdown("---")
                                
                                # Add to chat history
                                st.session_state.chat_history.append((user_question, answer))
                                
                            except Exception as e:
                                st.error(f"Error generating response: {e}")
            
            # Clear chat button
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
    
    # --- ANALYTICS DASHBOARD ---
    with tab4:
        show_analytics_dashboard()

if __name__ == "__main__":
    main()