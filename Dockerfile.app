FROM python:3.11-slim

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# The app only calls the API, so it needs neither the model nor src/.
COPY app ./app

# Streamlit expects a home directory, so this user gets one.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8501

# Headless mode skips the browser launch and the first-run email prompt.
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]