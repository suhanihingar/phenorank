.PHONY: install data test benchmark quick app
install:   ; pip install -e ".[dev]"
data:      ; phenorank fetch-data --dest data && phenorank verify-data --dest data
test:      ; pytest
quick:     ; phenorank benchmark --data data --out results_quick --quick
benchmark: ; phenorank benchmark --data data --out results
app:       ; streamlit run app/streamlit_app.py
