FROM python:3.10-slim

RUN pip install --no-cache-dir torch transformers flask

RUN python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; \
tokenizer = AutoTokenizer.from_pretrained('mosaicml/mpt-7b'); \
model = AutoModelForCausalLM.from_pretrained('mosaicml/mpt-7b');"

COPY app.py /app/app.py
WORKDIR /app
CMD ["python", "app.py"]
