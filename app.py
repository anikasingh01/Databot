"""
Data Analyst Chatbot - Main Application
========================================
A Streamlit-based chatbot that analyzes CSV data using:
- Pandas for data manipulation
- Plotly for interactive charts
- LangChain agents with OpenAI LLM
- Custom Python REPL tool for dynamic analysis
"""

import streamlit as st
import pandas as pd
import os
import json
from io import StringIO

# ── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Data Analyst Chatbot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS Styling ───────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    /* Root theme */
    :root {
        --bg-primary: #0d0f14;
        --bg-card: #161b27;
        --accent: #00e5ff;
        --accent2: #7c3aed;
        --text: #e2e8f0;
        --text-muted: #64748b;
        --border: #1e293b;
    }

    /* Hide default Streamlit elements */
    #MainMenu, footer, header { visibility: hidden; }

    /* Main background */
    .stApp {
        background: #0d0f14;
        font-family: 'DM Sans', sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0a0c10 !important;
        border-right: 1px solid #1e293b;
    }

    /* Chat messages */
    .user-msg {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        border-left: 3px solid #00e5ff;
        padding: 14px 18px;
        border-radius: 0 12px 12px 12px;
        margin: 10px 0;
        color: #e2e8f0;
        font-size: 15px;
    }

    .bot-msg {
        background: linear-gradient(135deg, #161b27, #1a2035);
        border-left: 3px solid #7c3aed;
        padding: 14px 18px;
        border-radius: 0 12px 12px 12px;
        margin: 10px 0;
        color: #cbd5e1;
        font-size: 15px;
    }

    /* Title styling */
    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 28px;
        font-weight: 700;
        color: #00e5ff;
        letter-spacing: -0.5px;
        margin-bottom: 4px;
    }

    .sub-title {
        color: #64748b;
        font-size: 14px;
        margin-bottom: 24px;
    }

    /* Data preview table */
    .dataframe {
        font-size: 13px !important;
    }

    /* Metric cards */
    .metric-card {
        background: #161b27;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }

    /* Input box */
    .stTextInput > div > div > input {
        background: #161b27 !important;
        color: #e2e8f0 !important;
        border: 1px solid #1e293b !important;
        border-radius: 8px !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00e5ff20, #7c3aed20) !important;
        border: 1px solid #00e5ff !important;
        color: #00e5ff !important;
        border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 13px !important;
        transition: all 0.2s ease !important;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #00e5ff40, #7c3aed40) !important;
        transform: translateY(-1px) !important;
    }

    /* File uploader */
    .stFileUploader {
        background: #161b27 !important;
        border: 2px dashed #1e293b !important;
        border-radius: 12px !important;
    }

    /* Spinner color */
    .stSpinner > div {
        border-top-color: #00e5ff !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background: #161b27 !important;
        color: #00e5ff !important;
        border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Imports (with error handling) ───────────────────────────────────────────
try:
    from langchain_openai import ChatOpenAI
    from langchain.agents import AgentExecutor
    from langchain_experimental.agents import create_pandas_dataframe_agent
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

import plotly.express as px
import plotly.graph_objects as go

# ── Session State Initialization ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "df" not in st.session_state:
    st.session_state.df = None
if "agent" not in st.session_state:
    st.session_state.agent = None
if "filename" not in st.session_state:
    st.session_state.filename = None


# ════════════════════════════════════════════════════════════════
#  AGENT SETUP
# ════════════════════════════════════════════════════════════════
def create_agent(df: pd.DataFrame, api_key: str):
    """
    Creates a LangChain Pandas DataFrame Agent.

    How it works:
    - ChatOpenAI: wraps GPT-4o-mini as the LLM brain
    - create_pandas_dataframe_agent: gives the LLM tools to
      run Python/Pandas code on the DataFrame
    - verbose=True: prints agent reasoning steps to the console
    - allow_dangerous_code=True: enables Python execution (safe in local env)
    """
    llm = ChatOpenAI(
        model="gpt-4o-mini",   # Fast + affordable model
        temperature=0,          # 0 = deterministic, factual answers
        api_key=api_key
    )

    agent = create_pandas_dataframe_agent(
        llm=llm,
        df=df,
        verbose=True,           # Shows chain-of-thought in terminal
        allow_dangerous_code=True,  # Required for code execution
        agent_type="tool-calling",  # Uses modern function-calling API
        max_iterations=10,      # Prevents infinite loops
    )
    return agent


# ════════════════════════════════════════════════════════════════
#  CHART GENERATION
# ════════════════════════════════════════════════════════════════
def auto_generate_chart(df: pd.DataFrame, query: str):
    """
    Detects what kind of chart to show based on the user's question.
    Uses keyword matching to pick the right Plotly chart type.

    Returns a Plotly figure or None.
    """
    query_lower = query.lower()
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # ── Trend / Line Chart ──────────────────────────────────────
    if any(kw in query_lower for kw in ["trend", "over time", "monthly", "daily", "yearly", "time series"]):
        date_cols = [c for c in df.columns if any(
            d in c.lower() for d in ["date", "month", "year", "time", "day"]
        )]
        if date_cols and numeric_cols:
            fig = px.line(
                df, x=date_cols[0], y=numeric_cols[0],
                title=f"📈 Trend: {numeric_cols[0]} over {date_cols[0]}",
                template="plotly_dark",
                color_discrete_sequence=["#00e5ff"]
            )
            fig.update_layout(
                paper_bgcolor="#161b27",
                plot_bgcolor="#0d0f14",
                font=dict(color="#e2e8f0")
            )
            return fig

    # ── Best / Top / Worst → Bar Chart ─────────────────────────
    if any(kw in query_lower for kw in ["best", "top", "worst", "compare", "which", "highest", "lowest"]):
        if categorical_cols and numeric_cols:
            agg_df = df.groupby(categorical_cols[0])[numeric_cols[0]].sum().reset_index()
            agg_df = agg_df.sort_values(numeric_cols[0], ascending=False).head(10)

            fig = px.bar(
                agg_df,
                x=categorical_cols[0],
                y=numeric_cols[0],
                title=f"🏆 {numeric_cols[0]} by {categorical_cols[0]}",
                template="plotly_dark",
                color=numeric_cols[0],
                color_continuous_scale=["#7c3aed", "#00e5ff"]
            )
            fig.update_layout(
                paper_bgcolor="#161b27",
                plot_bgcolor="#0d0f14",
                font=dict(color="#e2e8f0")
            )
            return fig

    # ── Distribution → Histogram ────────────────────────────────
    if any(kw in query_lower for kw in ["distribution", "spread", "histogram", "range"]):
        if numeric_cols:
            fig = px.histogram(
                df, x=numeric_cols[0],
                title=f"📊 Distribution of {numeric_cols[0]}",
                template="plotly_dark",
                color_discrete_sequence=["#7c3aed"]
            )
            fig.update_layout(
                paper_bgcolor="#161b27",
                plot_bgcolor="#0d0f14",
                font=dict(color="#e2e8f0")
            )
            return fig

    # ── Correlation → Scatter ───────────────────────────────────
    if any(kw in query_lower for kw in ["correlation", "relationship", "scatter", "vs"]):
        if len(numeric_cols) >= 2:
            fig = px.scatter(
                df, x=numeric_cols[0], y=numeric_cols[1],
                title=f"🔗 {numeric_cols[0]} vs {numeric_cols[1]}",
                template="plotly_dark",
                color_discrete_sequence=["#00e5ff"]
            )
            fig.update_layout(
                paper_bgcolor="#161b27",
                plot_bgcolor="#0d0f14",
                font=dict(color="#e2e8f0")
            )
            return fig

    # ── Share / Proportion → Pie Chart ─────────────────────────
    if any(kw in query_lower for kw in ["share", "proportion", "percentage", "pie", "breakdown"]):
        if categorical_cols and numeric_cols:
            agg_df = df.groupby(categorical_cols[0])[numeric_cols[0]].sum().reset_index()
            fig = px.pie(
                agg_df,
                names=categorical_cols[0],
                values=numeric_cols[0],
                title=f"🥧 {numeric_cols[0]} share by {categorical_cols[0]}",
                template="plotly_dark",
                color_discrete_sequence=px.colors.sequential.Plasma
            )
            fig.update_layout(
                paper_bgcolor="#161b27",
                font=dict(color="#e2e8f0")
            )
            return fig

    return None  # No chart matched


# ════════════════════════════════════════════════════════════════
#  FALLBACK ANALYSIS (when no API key)
# ════════════════════════════════════════════════════════════════
def fallback_analysis(df: pd.DataFrame, query: str) -> str:
    """
    Pure Pandas analysis when no OpenAI API key is provided.
    Handles common questions with rule-based logic.
    """
    query_lower = query.lower()
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    if any(kw in query_lower for kw in ["best", "top", "highest"]):
        if categorical_cols and numeric_cols:
            result = df.groupby(categorical_cols[0])[numeric_cols[0]].sum()
            best = result.idxmax()
            val = result.max()
            return (f"🏆 **Best {categorical_cols[0]}**: `{best}` "
                    f"with total **{numeric_cols[0]}** = `{val:,.2f}`\n\n"
                    f"Top 5:\n{result.nlargest(5).to_markdown()}")

    if any(kw in query_lower for kw in ["worst", "lowest", "least"]):
        if categorical_cols and numeric_cols:
            result = df.groupby(categorical_cols[0])[numeric_cols[0]].sum()
            worst = result.idxmin()
            val = result.min()
            return (f"📉 **Worst {categorical_cols[0]}**: `{worst}` "
                    f"with total **{numeric_cols[0]}** = `{val:,.2f}`\n\n"
                    f"Bottom 5:\n{result.nsmallest(5).to_markdown()}")

    if any(kw in query_lower for kw in ["summary", "overview", "describe", "statistics"]):
        desc = df.describe().round(2).to_markdown()
        return f"📋 **Statistical Summary:**\n\n{desc}"

    if any(kw in query_lower for kw in ["trend", "over time", "monthly"]):
        date_cols = [c for c in df.columns if any(
            d in c.lower() for d in ["date", "month", "year"]
        )]
        if date_cols and numeric_cols:
            trend = df.groupby(date_cols[0])[numeric_cols[0]].sum()
            return (f"📈 **{numeric_cols[0]} over {date_cols[0]}:**\n\n"
                    f"{trend.to_markdown()}")

    if "average" in query_lower or "mean" in query_lower:
        if numeric_cols:
            means = df[numeric_cols].mean().round(2)
            return f"📊 **Column Averages:**\n\n{means.to_markdown()}"

    if "total" in query_lower or "sum" in query_lower:
        if numeric_cols:
            totals = df[numeric_cols].sum().round(2)
            return f"🔢 **Column Totals:**\n\n{totals.to_markdown()}"

    # Default: show dataset shape + column info
    info = f"""
**📁 Dataset Overview:**
- **Rows:** {len(df):,}
- **Columns:** {len(df.columns)}
- **Numeric columns:** {', '.join(numeric_cols) if numeric_cols else 'None'}
- **Category columns:** {', '.join(categorical_cols) if categorical_cols else 'None'}

**Column Details:**
{df.dtypes.to_markdown()}

Try asking: *"Show sales trends"*, *"Which product is best?"*, *"Show distribution of sales"*
"""
    return info


# ════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="main-title">📊 DataBot</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">AI-Powered CSV Analyst</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**🔑 API Configuration**")

    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-... (optional)",
        help="Leave blank to use built-in Pandas analysis"
    )

    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        st.success("✅ API key set — LangChain agent enabled!")
    else:
        st.info("ℹ️ No key? Using smart Pandas fallback.")

    st.markdown("---")
    st.markdown("**📂 Upload Your CSV**")

    uploaded_file = st.file_uploader(
        "Drop a CSV file here",
        type=["csv"],
        help="Your data stays local — never sent anywhere without your key"
    )

    # ── Load sample data button ──────────────────────────────────
    st.markdown("**🧪 Or try sample data:**")
    if st.button("📦 Load Sales Sample"):
        sample_csv = """Date,Product,Region,Sales,Units,Profit
2024-01,Laptop,North,45000,30,12000
2024-01,Phone,North,32000,80,8500
2024-01,Tablet,South,18000,45,4200
2024-02,Laptop,South,52000,35,14500
2024-02,Phone,East,29000,72,7200
2024-02,Tablet,West,22000,55,5100
2024-03,Laptop,East,61000,42,17000
2024-03,Phone,West,38000,95,9800
2024-03,Tablet,North,15000,38,3400
2024-04,Laptop,West,48000,32,13200
2024-04,Phone,South,41000,102,10500
2024-04,Tablet,East,19000,48,4400
2024-05,Laptop,North,55000,37,15200
2024-05,Phone,North,35000,88,8900
2024-05,Tablet,South,21000,52,4900
2024-06,Laptop,South,63000,43,17800
2024-06,Phone,East,44000,110,11300
2024-06,Tablet,West,17000,42,3900"""
        st.session_state.df = pd.read_csv(StringIO(sample_csv))
        st.session_state.filename = "sales_sample.csv"
        st.session_state.agent = None
        st.session_state.messages = []
        st.success("✅ Sample data loaded!")
        st.rerun()

    # ── Process uploaded file ────────────────────────────────────
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            st.session_state.filename = uploaded_file.name
            st.session_state.agent = None   # Reset agent for new file
            st.session_state.messages = []  # Clear chat
            st.success(f"✅ Loaded: {uploaded_file.name}")
            st.info(f"📐 {df.shape[0]} rows × {df.shape[1]} columns")
        except Exception as e:
            st.error(f"❌ Error reading file: {e}")

    # ── Dataset quick stats ─────────────────────────────────────
    if st.session_state.df is not None:
        df = st.session_state.df
        st.markdown("---")
        st.markdown("**📊 Quick Stats**")
        cols = st.columns(2)
        cols[0].metric("Rows", f"{len(df):,}")
        cols[1].metric("Cols", len(df.columns))
        numeric_count = len(df.select_dtypes(include='number').columns)
        cols[0].metric("Numeric", numeric_count)
        cols[1].metric("Missing", int(df.isnull().sum().sum()))

    st.markdown("---")
    st.markdown("**💡 Sample Questions**")
    st.markdown("""
- `Show sales trends`
- `Which product is best?`
- `Show distribution of sales`
- `Compare regions`
- `Give me a summary`
- `What is the average profit?`
    """)

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# ════════════════════════════════════════════════════════════════
#  MAIN CONTENT AREA
# ════════════════════════════════════════════════════════════════
st.markdown('<div class="main-title">📊 Data Analyst Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload a CSV → ask questions → get insights + charts</div>',
            unsafe_allow_html=True)

# ── If no data loaded ────────────────────────────────────────────
if st.session_state.df is None:
    st.markdown("""
    <div style="
        background: #161b27;
        border: 1px dashed #1e293b;
        border-radius: 16px;
        padding: 48px;
        text-align: center;
        margin-top: 40px;
    ">
        <div style="font-size: 64px; margin-bottom: 16px;">📂</div>
        <div style="font-family: 'Space Mono', monospace; font-size: 22px;
                    color: #00e5ff; margin-bottom: 12px;">No Data Loaded</div>
        <div style="color: #64748b; font-size: 16px;">
            Upload a CSV file from the sidebar, or click <b>Load Sales Sample</b> to get started instantly.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Data Preview ─────────────────────────────────────────────────
df = st.session_state.df

with st.expander(f"📋 Preview: {st.session_state.filename}", expanded=False):
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Showing first 10 of {len(df):,} rows")

# ── Initialize agent (once per DataFrame) ───────────────────────
if LANGCHAIN_AVAILABLE and api_key and st.session_state.agent is None:
    with st.spinner("🔧 Initializing LangChain agent..."):
        try:
            st.session_state.agent = create_agent(df, api_key)
            st.success("✅ LangChain agent ready!")
        except Exception as e:
            st.error(f"❌ Agent error: {e}")

# ── Display chat history ─────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-msg">👤 {msg["content"]}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-msg">🤖 {msg["content"]}</div>',
                    unsafe_allow_html=True)
        # Re-render saved charts
        if "chart" in msg and msg["chart"] is not None:
            st.plotly_chart(msg["chart"], use_container_width=True)


# ════════════════════════════════════════════════════════════════
#  CHAT INPUT
# ════════════════════════════════════════════════════════════════
user_input = st.chat_input("Ask anything about your data...")

if user_input:
    # Save user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.markdown(f'<div class="user-msg">👤 {user_input}</div>', unsafe_allow_html=True)

    # Generate chart first (keyword-based, always works)
    chart = auto_generate_chart(df, user_input)

    # ── Get AI / Fallback response ───────────────────────────────
    with st.spinner("🧠 Analyzing your data..."):
        try:
            if st.session_state.agent:
                # ── LangChain Agent path ─────────────────────────
                # The agent reasons step-by-step, writes Python code,
                # runs it against the DataFrame, and returns an answer
                raw = st.session_state.agent.invoke({"input": user_input})
                response = raw.get("output", str(raw))
            else:
                # ── Fallback: pure Pandas analysis ───────────────
                response = fallback_analysis(df, user_input)

        except Exception as e:
            response = (f"⚠️ Encountered an issue: `{e}`\n\n"
                        f"Falling back to Pandas analysis:\n\n"
                        f"{fallback_analysis(df, user_input)}")

    # ── Render response ──────────────────────────────────────────
    st.markdown(f'<div class="bot-msg">🤖 {response}</div>', unsafe_allow_html=True)
    if chart:
        st.plotly_chart(chart, use_container_width=True)

    # ── Save to history ──────────────────────────────────────────
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "chart": chart
    })
