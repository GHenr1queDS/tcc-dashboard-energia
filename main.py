"""Ponto de orientação para execução do projeto."""

from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).parent
    print("Pipeline do TCC — comandos principais:\n")
    print(r"  .\.venv\Scripts\python.exe 1_extrator.py --start-year 2024 --end-year 2026")
    print(r"  .\.venv\Scripts\python.exe 2_processador.py --start-year 2024 --end-year 2026")
    print(r"  .\.venv\Scripts\streamlit.exe run 3_dashboard.py")
    print(r"  .\.venv\Scripts\python.exe -m pytest -q")
    print(f"\nConsulte {root / 'README.md'} para detalhes.")
