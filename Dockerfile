FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y build-essential gcc

COPY pip.conf /etc/pip.conf

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Задаем дефолтные настройки JupyterLab (автозакрытие скобок)
RUN mkdir -p /usr/local/share/jupyter/lab/settings && \
    echo '{"@jupyterlab/notebook-extension:tracker": {"codeCellConfig": {"autoClosingBrackets": true}}, "@jupyterlab/fileeditor-extension:plugin": {"editorConfig": {"autoClosingBrackets": true}}}' > /usr/local/share/jupyter/lab/settings/overrides.json

EXPOSE 8888
