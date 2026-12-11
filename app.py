import os
import json
import time
import requests
import streamlit as st

from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Job Search Agent",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 2. LOAD ENVIRONMENT VARIABLES
# =====================================================

load_dotenv()


def get_secret(key):

    # Streamlit Secrets (Production)
    try:
        value = st.secrets.get(key)
        if value:
            return value
    except Exception:
        pass

    # Local .env file
    return os.getenv(key)


JSEARCH_API_KEY = get_secret("JSEARCH_API_KEY")
NVIDIA_API_KEY = get_secret("NVIDIA_API_KEY")


# =====================================================
# 3. VALIDATE API KEYS
# =====================================================

if not JSEARCH_API_KEY or not NVIDIA_API_KEY:

    st.error(
        "API keys are missing. Please configure "
        "JSEARCH_API_KEY and NVIDIA_API_KEY."
    )

    st.stop()


# =====================================================
# 4. CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #0b1120,
            #111827,
            #172554
        );
        color: #f8fafc;
    }

    .main .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1 {
        color: #ffffff;
        font-size: 38px !important;
        font-weight: 800 !important;
    }

    h2, h3 {
        color: #e2e8f0 !important;
    }

    p, label, span {
        color: #e2e8f0;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 17px;
        margin-bottom: 30px;
    }

    .job-card {
        background: linear-gradient(
            145deg,
            #1e293b,
            #172033
        );

        border: 1px solid #334155;
        border-radius: 14px;

        padding: 22px;
        margin-bottom: 18px;

        box-shadow: 0 5px 20px rgba(0,0,0,0.25);
    }

    .job-title {
        color: #60a5fa;
        font-size: 22px;
        font-weight: 700;
        margin-bottom: 12px;
    }

    .job-info {
        color: #cbd5e1;
        font-size: 15px;
        line-height: 1.9;
    }

    .apply-button {
        display: inline-block;
        background: #2563eb;
        color: white !important;
        padding: 10px 20px;
        border-radius: 8px;
        text-decoration: none !important;
        font-weight: 600;
        margin-top: 12px;
    }

    .apply-button:hover {
        background: #1d4ed8;
    }

    div.stButton > button {
        background: #2563eb;
        color: white;
        border-radius: 9px;
        border: none;
        height: 45px;
        font-weight: 700;
    }

    div.stButton > button:hover {
        background: #1d4ed8;
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 5. SESSION STATE
# =====================================================

if "jobs" not in st.session_state:
    st.session_state.jobs = []

if "search_performed" not in st.session_state:
    st.session_state.search_performed = False

if "error_message" not in st.session_state:
    st.session_state.error_message = None


# =====================================================
# 6. API REQUEST WITH RETRIES
# =====================================================

def create_session():

    session = requests.Session()

    retries = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )

    adapter = HTTPAdapter(max_retries=retries)

    session.mount("https://", adapter)

    return session


# =====================================================
# 7. CACHED JOB SEARCH API
# =====================================================

@st.cache_data(ttl=300, show_spinner=False)
def fetch_jobs(
    query,
    date_posted,
    remote_only,
    api_key
):

    session = create_session()

    response = session.get(

        url="https://api.openwebninja.com/jsearch/search-v2",

        headers={
            "X-API-KEY": api_key
        },

        params={
            "query": query,
            "country": "in",
            "date_posted": date_posted,
            "remote_jobs_only": str(remote_only).lower()
        },

        timeout=(10, 30)
    )

    response.raise_for_status()

    data = response.json()

    jobs = data.get("data", {}).get("jobs", [])

    if not isinstance(jobs, list):
        raise ValueError("Unexpected response received from job API.")

    return jobs


# =====================================================
# 8. LANGCHAIN SEARCH TOOL
# =====================================================

@tool
def search_job(query: str):
    """
    Search for job postings based on the user's query.

    Returns job title, company, location, job type,
    posted time and application link.
    """

    if not query or not query.strip():
        raise ValueError("Job search query cannot be empty.")

    print("Job search tool started...")

    raw_jobs = fetch_jobs(
        query=query,
        date_posted=st.session_state.selected_date,
        remote_only=st.session_state.selected_remote,
        api_key=JSEARCH_API_KEY
    )

    jobs = [

        {
            "Job Title": job.get("job_title") or "Not specified",

            "Company Name": job.get("employer_name") or "Not specified",

            "Location": job.get("job_location") or "Not specified",

            "Job Type": job.get("job_employment_type") or "Not specified",

            "Posted Time": job.get("job_posted_at") or "Not specified",

            "Apply Link": job.get("job_apply_link") or ""

        }

        for job in raw_jobs

    ]

    print("API response received successfully.")

    return json.dumps(jobs)


# =====================================================
# 9. INITIALIZE NVIDIA LLM AND AGENT
# =====================================================

@st.cache_resource
def initialize_agent():

    llm = ChatNVIDIA(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        temperature=0,
        api_key=NVIDIA_API_KEY
    )

    tools = [search_job]

    agent = create_agent(
        model=llm,
        tools=tools
    )

    return agent


# =====================================================
# 10. MAIN APPLICATION HEADER
# =====================================================

st.title("💼 AI Job Search Agent")

st.markdown(
    """
    <div class="subtitle">

    Discover relevant job opportunities using
    LangChain, NVIDIA AI and real-time job search.

    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 11. JOB SEARCH FORM
# =====================================================

st.subheader("🔎 Find Your Next Opportunity")

with st.form("job_search_form"):

    col1, col2 = st.columns(2)

    with col1:

        job_role = st.text_input(
            "Job Role",
            placeholder="Example: Data Analyst"
        )

    with col2:

        location = st.text_input(
            "Location",
            value="India",
            placeholder="Example: Noida"
        )

    col3, col4, col5 = st.columns(3)

    with col3:

        date_posted = st.selectbox(
            "Date Posted",
            [
                "today",
                "3days",
                "week",
                "month",
                "all"
            ],
            format_func=lambda x: {
                "today": "Today",
                "3days": "Last 3 Days",
                "week": "Last 7 Days",
                "month": "Last 30 Days",
                "all": "Any Time"
            }[x]
        )

    with col4:

        remote_only = st.checkbox(
            "Remote Jobs Only"
        )

    with col5:

        number_of_results = st.selectbox(
            "Number of Results",
            [5, 10, 15, 20, 25, 50],
            index=1
        )

    search_button = st.form_submit_button(
        "🔍 Search Jobs",
        use_container_width=True
    )


# =====================================================
# 12. EXECUTE JOB SEARCH
# =====================================================

if search_button:

    if not job_role.strip():

        st.session_state.error_message = (
            "Please enter a job role before searching."
        )

        st.session_state.jobs = []

        st.session_state.search_performed = True

    elif not location.strip():

        st.session_state.error_message = (
            "Please enter a location."
        )

        st.session_state.jobs = []

        st.session_state.search_performed = True

    else:

        st.session_state.jobs = []

        st.session_state.error_message = None

        st.session_state.search_performed = True

        st.session_state.selected_date = date_posted

        st.session_state.selected_remote = remote_only

        search_query = f"{job_role.strip()} in {location.strip()}"

        try:

            with st.spinner(
                "🤖 AI Agent is searching for relevant jobs..."
            ):

                agent = initialize_agent()

                user_prompt = f"""
                Find job opportunities for {search_query}.

                Use the search_job tool to retrieve actual job postings.

                Return the search results without inventing jobs.
                """

                result = agent.invoke(
                    {
                        "messages": [
                            HumanMessage(content=user_prompt)
                        ]
                    }
                )

                # Extract the actual tool output
                tool_results = [
                    message
                    for message in result["messages"]
                    if getattr(message, "name", None) == "search_job"
                ]

                if not tool_results:

                    raise ValueError(
                        "The AI agent did not return job search results."
                    )

                jobs = json.loads(tool_results[-1].content)

                if not isinstance(jobs, list):

                    raise ValueError(
                        "Invalid job search response."
                    )

                st.session_state.jobs = jobs[:number_of_results]

        except requests.exceptions.Timeout:

            st.session_state.error_message = (
                "The job search service timed out. Please try again."
            )

        except requests.exceptions.HTTPError as error:

            status = (
                error.response.status_code
                if error.response is not None
                else "Unknown"
            )

            if status == 401 or status == 403:

                st.session_state.error_message = (
                    "API authentication failed. Please check your API key."
                )

            elif status == 429:

                st.session_state.error_message = (
                    "API request limit reached. Please try again later."
                )

            else:

                st.session_state.error_message = (
                    f"Job search service returned an error ({status})."
                )

        except requests.exceptions.RequestException:

            st.session_state.error_message = (
                "Unable to connect to the job search service."
            )

        except Exception:

            st.session_state.error_message = (
                "Something went wrong while searching. "
                "Please try again."
            )

            print("Job search error:", "Application execution failed")


# =====================================================
# 13. DISPLAY ERROR MESSAGE
# =====================================================

if st.session_state.error_message:

    st.error(st.session_state.error_message)


# =====================================================
# 14. DISPLAY JOB RESULTS
# =====================================================

if st.session_state.search_performed:

    st.divider()

    st.subheader("📋 Job Search Results")

    jobs = st.session_state.jobs

    if jobs:

        st.success(
            f"Found {len(jobs)} job opportunities."
        )

        for index, job in enumerate(jobs, start=1):

            title = job.get("Job Title", "Not specified")

            company = job.get(
                "Company Name",
                "Not specified"
            )

            location = job.get(
                "Location",
                "Not specified"
            )

            job_type = job.get(
                "Job Type",
                "Not specified"
            )

            posted = job.get(
                "Posted Time",
                "Not specified"
            )

            apply_link = job.get("Apply Link", "")

            st.markdown(

                f"""
                <div class="job-card">

                    <div class="job-title">
                        {index}. {title}
                    </div>

                    <div class="job-info">

                        🏢 <b>Company:</b> {company}<br>

                        📍 <b>Location:</b> {location}<br>

                        💼 <b>Job Type:</b> {job_type}<br>

                        🕒 <b>Posted:</b> {posted}

                    </div>

                    {
                        f'<a class="apply-button" href="{apply_link}" target="_blank" rel="noopener noreferrer">Apply Now →</a>'
                        if apply_link.startswith(("https://", "http://"))
                        else '<span>Application link unavailable</span>'
                    }

                </div>
                """,

                unsafe_allow_html=True

            )

    else:

        st.warning(
            "No matching jobs found. Try changing your search filters."
        )


# =====================================================
# 15. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b;">

        AI Job Search Agent |
        Powered by LangChain, NVIDIA AI and Streamlit

    </div>
    """,
    unsafe_allow_html=True
)