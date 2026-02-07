FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Downloading stopwords to docker (it can't run without it)
RUN python -m nltk.downloader stopwords punkt punkt_tab wordnet

# Create folders
RUN mkdir -p src/train

# copy code
COPY src/data_loader.py ./src/data_loader.py
COPY src/train/train.py ./src/train/train.py
COPY src/data_prep.py ./src/data_prep.py
COPY config.py ./config.py

ENTRYPOINT ["python", "-u", "src/train/train.py"]
