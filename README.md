# Insurance Fraud Detection System with LangChain and OpenRouter

This project implements an intelligent insurance fraud detection system using LangChain, OpenRouter AI, and Streamlit. The system uses few-shot learning to analyze insurance claims and determine if they are legitimate or fraudulent.

## 🔍 Features

- Single claim analysis with real-time results
- Batch processing of multiple claims via JSON upload
- Analytics dashboard for tracking trends and patterns
- Few-shot learning approach with example cases
- Database integration for historical analysis
- City-based tracking of claims
- Beautiful Streamlit UI with progress tracking

## 🛠️ Prerequisites

- Python 3.8+
- pip (Python package manager)
- OpenRouter API key

## 📦 Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/insurance-fraud-detection.git
cd insurance-fraud-detection
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
# On Windows
.\venv\Scripts\activate
# On Unix or MacOS
source venv/bin/activate
```

3. Install required packages:
```bash
pip install streamlit langchain langchain-openai python-dotenv
```

## 🔧 Project Structure

```
insurance-fraud-detection/
├── main.py                # Main application file
├── dashboard.py          # Analytics dashboard implementation
├── fraud-detect.py       # Core fraud detection logic
├── app.py               # Streamlit app configuration
└── README.md            # Project documentation
```

## 🚀 Step-by-Step Implementation

### 1. Setting Up the Environment

1. Create a new project directory and set up a virtual environment
2. Install required packages
3. Create an account on OpenRouter to get an API key

### 2. Implementing the Core Components

#### 2.1. Few-Shot Learning Setup (`main.py`)

1. Create example cases with known fraud/legitimate outcomes
2. Set up prompt templates using LangChain
3. Implement the fraud analysis function using OpenRouter AI

```python
# Example of setting up few-shot learning
from langchain.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain

# Create example template
example_template = """
Claim ID: {claim_id}
...
Analysis: {analysis}
"""

# Set up the prompt template
example_prompt = PromptTemplate(
    input_variables=[...],
    template=example_template
)
```

#### 2.2. Database Integration (`dashboard.py`)

1. Set up SQLite database for storing claims
2. Implement functions for saving and retrieving claim data
3. Create analytics queries for dashboard

```python
def init_database():
    # Create necessary tables
    pass

def save_claim_analysis(claim_data, analysis, decision, city):
    # Save claim to database
    pass
```

#### 2.3. Streamlit Interface (`app.py`)

1. Create the main application layout
2. Implement form inputs for claim data
3. Add batch processing functionality
4. Create analytics dashboard

### 3. Integrating AI Components

#### 3.1. OpenRouter AI Setup

1. Configure OpenRouter API:
```python
llm = ChatOpenAI(
    model="qwen/qwen3-235b-a22b-2507",
    openai_api_key=api_key,
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.3
)
```

2. Create the analysis chain:
```python
chain = LLMChain(llm=llm, prompt=few_shot_prompt)
```

#### 3.2. Implementing Few-Shot Learning

1. Define example cases with clear patterns
2. Create prompt templates for consistency
3. Set up the analysis chain

## 🔌 Configuration

1. Create a `.env` file in the project root:
```env
OPENROUTER_API_KEY=your-api-key-here
```

2. Configure the model parameters in `main.py`:
```python
model_name = "qwen/qwen3-235b-a22b-2507"
temperature = 0.3
```

## 🏃‍♂️ Running the Application

1. Start the Streamlit application:
```bash
streamlit run main.py
```

2. Access the web interface at `http://localhost:8501`

## 📊 Using the System

### Single Claim Analysis

1. Fill in the claim details form
2. Click "Analyze Claim"
3. Review the analysis results

### Batch Processing

1. Prepare a JSON file with multiple claims
2. Upload via the Batch Analysis tab
3. Process all claims at once

### Analytics Dashboard

1. View trends and patterns
2. Filter by date, city, or claim type
3. Export analytics data

## 🔍 How the AI Analysis Works

1. **Few-Shot Learning**: The system learns from example cases to understand patterns of legitimate and fraudulent claims.

2. **Analysis Factors**:
   - Previous claim history
   - Reporting delay
   - Documentation completeness
   - Claim amount reasonableness
   - Suspicious activity patterns

3. **Decision Process**:
   - Pattern matching with examples
   - Risk factor analysis
   - Documentation verification
   - Historical context consideration

## 🛡️ Best Practices

1. Keep example cases diverse and well-documented
2. Regularly update the training examples
3. Monitor and validate AI decisions
4. Maintain proper documentation of decisions
5. Regular database maintenance

## 🔄 Contributing

1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Support

For support or questions, please open an issue in the repository.

## 🙏 Acknowledgments

- LangChain for the powerful AI tools
- OpenRouter for AI model access
- Streamlit for the excellent UI framework