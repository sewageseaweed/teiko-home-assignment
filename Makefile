pipeline:
	python load_data.py

dashboard:
	streamlit run app.py

subset:
	python subset.py
