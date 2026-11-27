FROM python:3.14-slim

WORKDIR /app

#install the pinned runtime dependencies first, so a code change does not reinstall them
COPY pyproject.toml requirements.txt ./
RUN mkdir -p src/complaint_triage && touch src/complaint_triage/__init__.py \
    && pip install --no-cache-dir -c requirements.txt . \
    && pip uninstall -y complaint-triage

COPY src ./src
RUN pip install --no-cache-dir --no-deps .

#the model is trained outside the build (737 MB of data, 5 minutes) and copied in
COPY models/router.joblib ./models/router.joblib

EXPOSE 8888
CMD ["uvicorn", "complaint_triage.api:app", "--host", "0.0.0.0", "--port", "8888"]
