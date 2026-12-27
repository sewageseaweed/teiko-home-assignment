.PHONY: setup pipeline dashboard test

setup:
	pip install -r requirements.txt

pipeline:
	python load_data.py

dashboard:
	streamlit run app.py

test:
	pytest
