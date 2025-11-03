import os
import json
from datetime import date
from dotenv import load_dotenv

import streamlit as st

# Load environment variables
load_dotenv()
from langchain.prompts import PromptTemplate
from langchain.prompts import FewShotPromptTemplate
from langchain.chat_models import ChatOpenAI
from langchain.chains import LLMChain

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
Analyze each claim carefully and determine if it is *LEGITIMATE*, or *FRAUDULENT*.

*Fraud indicators to consider:*
1. Many prior claims or similar patterns
2. Long delay between incident and report
3. Claim amount too high for the severity
4. Missing police or supporting documentation
5. Inconsistent or vague descriptions
6. Suspicious activity flags

*Instructions:*
- Reason step-by-step.
- End with: Final Decision: LEGITIMATE, Final Decision: FRAUDULENT.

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
# LLM FUNCTION
# ---------------------------
def analyze_claim(claim_data, api_key, model_name="mistralai/mistral-7b"):
    llm = ChatOpenAI(
        model_name=model_name,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3)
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
    st.markdown("### Few-Shot LangChain + OpenRouter-based AI Fraud Analysis")

    with st.sidebar:
        st.header("⚙️ Configuration")
        api_key = os.getenv("OPENROUTER_API_KEY")
        model_name = "mistralai/mistral-7b"

    # Main navigation with Analytics Dashboard
    tab1, tab2, tab3 = st.tabs(["📝 Single Claim Analysis", "📊 Batch Analysis", "📈 Analytics Dashboard"])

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
            # NEW: Add city field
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
                        
                        # Add a button to view updated dashboard
                        if st.button("📊 View Updated Dashboard"):
                            st.session_state.active_tab = 2  # Switch to dashboard tab
                            st.rerun()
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
    
    # --- ANALYTICS DASHBOARD ---
    with tab3:
        show_analytics_dashboard()

if __name__ == "__main__":
    main()