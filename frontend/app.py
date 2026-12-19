 # ==============================================================================
# BLOCK: Imports & Backend Endpoint Config
# Loads standard/third-party modules and resolves the FastAPI base URL used by
# Streamlit (defaults to the Docker Compose service DNS name `backend`).
# ==============================================================================
import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000")

# ==============================================================================
# BLOCK: Page Metadata & Header
# Configures browser tab title/layout and renders the main app heading.
# ==============================================================================
st.set_page_config(page_title="Spotify Architecture RAG", page_icon="🎧", layout="wide")
st.title("🎧 Spotify Web App Architecture RAG")
st.caption("Ask questions grounded in `spotify_web_app_architecture.pdf`.")

# ==============================================================================
# BLOCK: Sidebar Controls & Health Check
# Provides the `top_k` chunk slider and a button to call GET /health on the
# FastAPI backend for quick connectivity diagnostics.
# ==============================================================================
with st.sidebar:
	st.header("Settings")
	top_k = st.slider("Retrieved chunks (top_k)", min_value=1, max_value=8, value=4)
	if st.button("Check Backend Health"):
		try:
			resp = requests.get(f"{BACKEND_URL}/health", timeout=10)
			resp.raise_for_status()
			st.json(resp.json())
		except Exception as exc:
			st.error(f"Health check failed: {exc}")

# ==============================================================================
# BLOCK: Question Input & RAG Query Execution
# Captures the user's question, sends POST /query to FastAPI, renders the
# returned answer, and displays expandable PDF page citations.
# ==============================================================================
question = st.text_area("Your question", placeholder="How does Spotify handle authentication and playback state?")

if st.button("Ask", type="primary"):
	if not question.strip():
		st.warning("Please enter a question.")
	else:
		with st.spinner("Searching PDF and generating answer..."):
			try:
				resp = requests.post(
					f"{BACKEND_URL}/query",
					json={"question": question.strip(), "top_k": top_k},
					timeout=120,
				)
				resp.raise_for_status()
				data = resp.json()

				st.subheader("Answer")
				st.write(data["answer"])

				sources = data.get("sources", [])
				if sources:
					st.subheader("Sources")
					for idx, src in enumerate(sources, start=1):
						with st.expander(f"Source {idx} — Page {src.get('page', 'N/A')}"):
							st.write(src.get("content", ""))
			except Exception as exc:
				st.error(f"Query failed: {exc}")
